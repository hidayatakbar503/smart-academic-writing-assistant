# Smart Academic Writing Assistant

A bilingual academic writing assistant built with Flask, Python, and lightweight NLP techniques. The application supports Bahasa Indonesia and English, with Indonesian as the default UI and primary analysis language.

## Features

- AI text detection with probability and suspicious sentence highlighting
- Paraphrasing/humanizer with formal and casual tones
- Writing evaluation with rule-based scores and suggestions
- Simple plagiarism checker against a local reference dataset
- Bilingual UI and language-aware preprocessing

## Quick Start

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the app:

```bash
python app.py
```

4. Open `http://127.0.0.1:5000`

## Notes

- The app includes graceful fallbacks when optional NLP libraries are unavailable.
- AI detection and plagiarism are educational prototype features and should not be treated as definitive proof.
