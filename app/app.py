# app/app.py
import os, argparse
from PIL import Image
from flask import Flask, request, render_template_string
import torch
from torchvision import transforms as T
import psycopg
from pgvector.psycopg import register_vector, Vector

from models.dtop import build_dtop
from models.resnet_head import build_resnet

HTML = """
<!doctype html>
<title>Leaf Search</title>
<h2>Leaf Search ({{model}})</h2>
<form method=post enctype=multipart/form-data>
  <input type=file name=file accept="image/*">
  <input type=submit value="Search top-3">
</form>
{% if results %}
  <h3>Results</h3>
  <ol>
  {% for r in results %}
    <li>{{r.path}} — L2: {{'%.4f'|format(r.dist)}} </li>
  {% endfor %}
  </ol>
{% endif %}
"""

def tfm_eval(size=224):
    return T.Compose([
        T.Resize(256),
        T.CenterCrop(size),
        T.ToTensor(),
        T.Normalize(mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5)),
    ])

def load_model(model_name, ckpt, device):
    if model_name == 'resnet':
        model = build_resnet().to(device).eval()
        if ckpt and os.path.isfile(ckpt):
            sd = torch.load(ckpt, map_location=device)
            model.load_state_dict(sd['state_dict'], strict=True)
        return model, 'resnet_features'
    elif model_name == 'dtop':
        model = build_dtop(local_pool='gap').to(device).eval()
        if ckpt and os.path.isfile(ckpt):
            sd = torch.load(ckpt, map_location=device)
            model.load_state_dict(sd['state_dict'], strict=True)
        return model, 'dtop_features'
    else:  # dtop_gem
        model = build_dtop(local_pool='gem').to(device).eval()
        if ckpt and os.path.isfile(ckpt):
            sd = torch.load(ckpt, map_location=device)
            model.load_state_dict(sd['state_dict'], strict=True)
        return model, 'dtop_gem_features'

def create_app(db_url, model_name, ckpt, device):
    app = Flask(__name__)
    model, column = load_model(model_name, ckpt, device)
    tf = tfm_eval(224)

    @app.route('/', methods=['GET','POST'])
    def index():
        results = None
        if request.method == 'POST' and 'file' in request.files:
            img = Image.open(request.files['file'].stream).convert('RGB')
            x = tf(img).unsqueeze(0).to(device)
            with torch.no_grad():
                vec = model(x)[0].detach().cpu().numpy().tolist()

            with psycopg.connect(db_url) as conn:
                register_vector(conn)
                with conn.cursor() as cur:
                    q = f"""
                        SELECT path, {column} <-> %s AS dist
                        FROM images
                        WHERE {column} IS NOT NULL
                        ORDER BY {column} <-> %s
                        LIMIT 3;
                    """
                    cur.execute(q, (Vector(vec), Vector(vec)))
                    rows = cur.fetchall()
                    results = [{'path': r[0], 'dist': float(r[1])} for r in rows]
        return render_template_string(HTML, results=results, model=model_name)

    return app

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--db_url', default=os.environ.get('DATABASE_URL',''))
    ap.add_argument('--model', choices=['resnet','dtop','dtop_gem'], default='dtop_gem')
    ap.add_argument('--ckpt', default='')
    ap.add_argument('--port', type=int, default=5000)
    args = ap.parse_args()

    assert args.db_url, "Cần --db_url hoặc $DATABASE_URL"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    app = create_app(args.db_url, args.model, args.ckpt, device)
    app.run(host='0.0.0.0', port=args.port, debug=False)

if __name__ == '__main__':
    main()
