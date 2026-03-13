# Phantom Assets

This directory stores PNG masks used to build the electronic phantom in `main.py`.

## Files

- `electronic_layer_depth05.png`: alpha-mask layer inserted at depth index `5`
- `electronic_layer_depth45.png`: alpha-mask layer inserted at depth index `45`

Both files are read through their alpha channel and converted into tensor slices inside `create_phantom()`.

## Expected Usage

- Location: `assets/phantoms/`
- Format: RGBA PNG
- Channel used by the code: alpha channel only
- Current consumer: `create_phantom()` in `main.py`

## Release Checklist

Before publishing the repository, update this file with:

- source of each asset
- whether you created it or derived it from external material
- redistribution/license status
- any preprocessing applied before committing it
