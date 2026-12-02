# Fast Pure Python 3 ROF — Multigrid, Bitpacking (SWAR) & 2D DP

Høyoptimalisert, krasjsikker og ren **Python 3 + NumPy**-implementasjon av **Rudin–Osher–Fatemi (ROF)** med 3-nivås multigrid, `uint64` bitpacking (SWAR), 2D dynamisk programmering (`cumsum` integralbilde), KLT-fargedekorrelasjon og parallell kjøring på 8 støytyper.

## Hva som gjør adaptive ekstra rask i ren Python 3
1. **3-nivås Multigrid (`4× → 2× → 1×`) + Batched `(C, H, W)` FISTA:** Kjører alle 3 fargekanalene samtidig i én sammenhengende `(3, H, W)`-array (3× mindre Python-overhead) og forhåndsdiffunderer lavfrekvente flater på `1/16` og `1/4` av pikslene.
2. **`uint64` Bitpacking (SWAR) for Salt & Pepper:** Pakker 64 piksler per `uint64`-ord med `np.packbits` og hopper over hele 64-pikslers blokker der `word == 0`, før sparsom $3\times 3 \to 5\times 5$ ikke-mettet median kun kjøres på aktive piksler.
3. **2D DP (`cumsum` integralbilde) $O(1)$ Guided Filter:** Konstant tid per piksel for krominans-polering og FFT-spektralbakgrunn.
4. **Automatisk BLAS-trådkontroll & full krasjsikring:** Håndterer `NaN`/`Inf`, 16-bit PNG/TIFF, RGBA, CMYK, EXIF-rotasjon, bittesmå bilder (`1×1`) og ensfargede bilder uten krasj.

## Filer
- `rof_fast.py` — Enkel frittstående modul og rask 640×360 RGB benchmark (`python rof_fast.py`).
- `rof_denoise.py` — Batched `(C, H, W)` peker-byttet FISTA + 3-nivås multigrid + auto-tuning.
- `rof_improved.py` — Batched Multigrid KLT-Bregman, `uint64` bitpacked impulsfilter, `rfft2` notch, Homomorfisk Log-ROF, Anscombe VST, $\mathrm{TGV}^2$, TV-$L^1$ og blind regime-detektor.
- `noise_models.py` — 8 støytyper med `NaN`/`Inf`-sikring.
- `parallel_runner.py` — Parallell motor (`ThreadPoolExecutor` / `ProcessPoolExecutor`) og krasjsikker bildelaster.
- `benchmark_levels.py` — 4-nivås benchmark (`0.05, 0.12, 0.22, 0.32`).
- `app_gui.py` — 3-faners GUI (*Bilder | Grafer | Fler-nivå*) med bildeopplasting.
- `test_rof.py` — **43 enhetstester** (matematikk, krasjsikring, bitpacking, multigrid og fler-nivå).

## Kjøring
```bash
# Rask benchmark (640x360 RGB):
python rof_fast.py

# Start GUI med bildeopplasting og 3 faner:
python app_gui.py

# Kjør alle 43 enhetstester:
python -m unittest test_rof.py -v
```

## Low noise
<img width="959" height="537" alt="image" src="https://github.com/user-attachments/assets/e51cf984-77f7-4580-815f-b9a79e503ef5" />
<img width="959" height="531" alt="image" src="https://github.com/user-attachments/assets/1b8aadbd-aeb8-45e0-8857-6b7a290776b5" />
<img width="959" height="528" alt="image" src="https://github.com/user-attachments/assets/f1074717-e26c-433a-beb1-3189dd5c2d62" />

## High noise

<img width="959" height="563" alt="image" src="https://github.com/user-attachments/assets/2206093b-2e13-48a6-88ac-2f545bf49a37" />
<img width="948" height="546" alt="image" src="https://github.com/user-attachments/assets/216b7ab4-e232-4b81-a363-b1abbb13af32" />
<img width="959" height="538" alt="image" src="https://github.com/user-attachments/assets/8908fa02-711b-4e9d-8134-61e611d939a0" />
