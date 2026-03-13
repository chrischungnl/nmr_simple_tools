# NMR Tools

A combined desktop application for visualizing and annotating 2D NMR spectra in NMRPipe format (`.ft2`).

Built with Python, PyQt5, and nmrglue.

---

## Features

### Overlay Generator
- Load and overlay multiple 2D NMR spectra (`.ft2` / NMRPipe format)
- **Auto-detection** of nucleus type (¹H, ¹³C, ¹⁵N, ³¹P, ¹⁹F) — automatically sets axis labels, limits, and tick intervals
- Per-spectrum controls: color, legend label, flip sign, transparency (alpha)
- Per-spectrum or global contour level controls (start level, number, multiplication factor)
- Reorder spectra with up/down buttons
- Draggable legend with font size and frame options
- Axis customization: titles, tick intervals, font sizes, tick/frame thickness, axis ppm range
- Export to PNG, JPEG, PDF, SVG, TIFF, or EPS with custom DPI and optional transparent background
- Save/load all settings as a JSON file

### Peak Assignment Editor
- Load a 2D NMR spectrum (`.ft2`) and an optional Sparky-format peak list (`.list`)
- **Auto-detection** of nucleus type for correct axis labels and limits
- Three interaction modes:
  - **Cursor** — click to select peaks, drag to reposition, double-click to add a new peak
  - **Zoom** — drag a rectangle to zoom in, right-click to reset view
  - **Select** — drag a rectangle to select multiple peaks at once
- Peak list panel with filter/search box
- Edit assignment labels and ppm coordinates directly
- Navigate peaks with Prev/Next buttons or ← → arrow keys
- Delete peaks (Delete key or button)
- Update peak heights from the spectrum data
- Export edited peak list as Sparky `.list` or `.csv`

---

## Requirements

- Python 3.8+
- nmrglue
- numpy
- matplotlib
- PyQt5

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Installation

```bash
git clone https://github.com/yourusername/nmr-tools.git
cd nmr-tools
pip install -r requirements.txt
```

---

## Usage

```bash
python nmr_tools.py
```

This opens the main window with two tabs: **Overlay Generator** and **Peak Assignment Editor**.

### Quick Start — Overlay Generator
1. Click **Load .ft2 Files** and select one or more NMRPipe spectra.
2. Adjust colors, contour levels, and transparency for each spectrum.
3. Expand **Axis Customization** to set axis labels, ranges, and tick intervals (auto-filled on load).
4. Click **Export Image...** to save the figure.

### Quick Start — Peak Assignment Editor
1. Click **Load Spectrum (.ft2)** to open a 2D spectrum.
2. Optionally click **Load Peaklist (.list)** to overlay an existing Sparky peak list.
3. Use **Cursor Mode** to click peaks and edit their assignments in the right panel.
4. Double-click on the spectrum to add a new peak.
5. Click **Export .list** or **Export CSV** to save the result.

### Supported Peaklist Format (Sparky `.list`)

```
Assignment       w1         w2       Height       Volume
------------------------------------------------------------------------
1           118.432      8.234   1.23456e+07   N/A
2           120.111      7.891   9.87654e+06   N/A
```

---

## Keyboard Shortcuts (Peak Assignment Editor)

| Key         | Action               |
|-------------|----------------------|
| ← / →       | Previous / Next peak |
| Delete      | Delete current peak  |
| Escape      | Clear selection      |

---

## File Support

| Format | Read | Notes                          |
|--------|------|--------------------------------|
| `.ft2` | ✓    | NMRPipe 2D processed spectrum  |
| `.ft`  | ✓    | NMRPipe 1D/2D processed        |
| `.list`| ✓    | Sparky peak list (read/write)  |
| `.csv` | ✓    | CSV export only                |
| `.json`| ✓    | Settings save/load             |

---

## License

MIT — see [LICENSE](LICENSE).

---

## Author

Chris Chung
