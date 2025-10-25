# db/ingest_from_csv.py
import os, argparse, json, pandas as pd
import psycopg
from pgvector.psycopg import register_vector, Vector

def parse_vec(s):
    if s is None or (isinstance(s, float) and pd.isna(s)): return None
    if isinstance(s, list): return s
    try:
        v = json.loads(s)
        return [float(x) for x in v]
    except Exception:
        return [float(x) for x in str(s).split()]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--db_url', required=True, help='postgresql://user:pass@host:5432/db')
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    with psycopg.connect(args.db_url) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute("""
                CREATE TABLE IF NOT EXISTS images (
                    id SERIAL PRIMARY KEY,
                    path TEXT UNIQUE,
                    resnet_features VECTOR(1536),
                    dtop_features VECTOR(1536),
                    dtop_gem_features VECTOR(1536)
                );
            """)
            for _, row in df.iterrows():
                path = row['path']
                v_res = parse_vec(row.get('resnet_features'))
                v_dtp = parse_vec(row.get('dtop_features'))
                v_gem = parse_vec(row.get('dtop_gem_features'))
                cur.execute("""
                    INSERT INTO images (path, resnet_features, dtop_features, dtop_gem_features)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (path) DO UPDATE SET
                      resnet_features = EXCLUDED.resnet_features,
                      dtop_features = EXCLUDED.dtop_features,
                      dtop_gem_features = EXCLUDED.dtop_gem_features;
                """, (path,
                      Vector(v_res) if v_res is not None else None,
                      Vector(v_dtp) if v_dtp is not None else None,
                      Vector(v_gem) if v_gem is not None else None))
        conn.commit()
    print(f"Ingested {len(df)} rows into 'images'")

if __name__ == '__main__':
    main()
