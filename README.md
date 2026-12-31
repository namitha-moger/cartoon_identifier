# Cartoon Identifier

A colourful, cartoon-themed Flask web application that identifies cartoon characters from uploaded images using Google Gemini (`gemini-3.5-flash-lite`) and structured JSON output.

## Features

- Upload **JPG, JPEG, PNG, or WEBP** images (up to **12 MB**).
- Live image preview before identification.
- In-memory **Pillow** processing: verifies real image files, auto-corrects orientation, resizes to a maximum of 1024 px, converts to JPEG, and strips hidden metadata (including location/EXIF).
- No uploaded images are saved permanently.
- Structured **13-field Pydantic JSON** response from Gemini (`gemini-3.5-flash-lite`).
- Clear error messages for invalid files, oversized images, internet issues, and rate limits (429).
- Responsive cartoon-themed interface for desktop and mobile.

## Project Structure

```text
cartoon_identifier/
├── app.py
├── templates/
│   └── index.html
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup & Running (Windows)

1. Create a `.env` file in the project root with your Gemini API key:

   ```text
   GEMINI_API_KEY=your_api_key_here
   ```

2. Create a virtual environment:

   ```powershell
   python -m venv .venv
   ```

3. Activate the virtual environment:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

4. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

5. Run the Flask app:

   ```powershell
   python app.py
   ```

6. Open `http://127.0.0.1:5000` in your browser.
"# cartoon_identifier" 
