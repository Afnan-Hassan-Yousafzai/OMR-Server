# OMR Server · Single-sheet scoring

**One image in, one score and two review lists out.** This FastAPI service reads a multiple-choice sheet with OpenCV. It uses the detected QR text when available and falls back to the supplied answer key.

## Run locally

```sh
python -m venv .venv
# Activate the virtual environment before installing packages.
python -m pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open [the local API docs](http://127.0.0.1:8000/docs). Use an anonymized image that matches the expected four-column layout.

## Request

```sh
curl -F "file=@sheet.jpg" -F "qr_payload=4:ABCD" http://127.0.0.1:8000/process-omr/
```

Both multipart fields are required. The example represents four questions with one answer each. The image QR, if decoded, takes precedence over the form value.

| Response field | Meaning |
| --- | --- |
| `success` | Indicates a completed evaluation when true |
| `total`, `score` | Question count and correct responses |
| `wrong_qs`, `unattempted` | One-based question numbers to review |
| `error` | Check this field even on HTTP 200 responses |

## How scoring works

[main.py](main.py) decodes the upload, finds the sheet contour, normalizes perspective, thresholds the image and compares dark pixels across four choices. Each column holds ten rows.

**Validation limits.** Keep the count between 1 and 40. If the key is shorter than the count, the current code defaults missing answers to A. Check the count and key length independently before trusting a score. Compare a blank sheet, an all-correct sheet and a sheet with one deliberate mistake.

For PDF, ZIP and spreadsheet workflows see the [OMR Lab service](https://github.com/Afnan-Hassan-Yousafzai/AI-Assignment-and-Project-Group/tree/main/src/omr-server-files). This standalone server exposes only the single-sheet route.

## Credits and license

[Afnan Hassan](https://github.com/Afnan-Hassan-Yousafzai) · [MIT License](LICENSE)

Include the copyright and permission notice in copies or substantial portions of the software. Third-party assets and dependencies retain their own terms.
