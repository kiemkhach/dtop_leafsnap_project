-- db/setup.sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS images (
    id SERIAL PRIMARY KEY,
    path TEXT UNIQUE,
    resnet_features VECTOR(1536),
    dtop_features VECTOR(1536),
    dtop_gem_features VECTOR(1536)
);

-- Tuỳ chọn: tạo index ANN (IVFFlat)
CREATE INDEX IF NOT EXISTS idx_images_resnet ON images USING ivfflat (resnet_features);
CREATE INDEX IF NOT EXISTS idx_images_dtop ON images USING ivfflat (dtop_features);
CREATE INDEX IF NOT EXISTS idx_images_dtop_gem ON images USING ivfflat (dtop_gem_features);
