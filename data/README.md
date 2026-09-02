# Datasets

Store converted images and JSON annotations here or set `DATA_ROOT` to an
external dataset directory. Dataset files are excluded from version control.

```
pannuke/
pannuke_3fold/
pannuke_raw/          # HuggingFace parquet cache for converters
consep/
consep_patches/
consep_raw/
busi/
cellnuclei/
```

See the root README for converter commands. Registration is automatic when the
annotation files exist (`DATA_ROOT` or `<repo>/data`).
