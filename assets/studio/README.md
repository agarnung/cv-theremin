# Estudio theremin

Herramienta local para construir, ajustar y montar el audio del theremin a partir
de una referencia (audio del vídeo o silbido).

## Uso

```bash
cd assets/studio
../../.venv/bin/python align_gui.py
# o simplemente: python3 align_gui.py  (se reejecuta con el .venv)
```

Abre http://127.0.0.1:8765

## Carpetas

- `media/`: vídeos de origen, referencias extraídas y WAVs generados.
- `pruebas_notas/`: candidatos WAV que aparecen en el selector.
- `versions/`: versiones antiguas de prueba.
- `finales/`: MP4 finales montados.

Las carpetas pesadas (`media/`, `finales/`, `pruebas_notas/`, `versions/`) están
ignoradas por git; la herramienta y los scripts sí se pueden versionar.
