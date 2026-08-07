import fitz


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract and concatenate text from every page in a PDF file.

    Args:
        pdf_path: Path to the PDF file to read.

    Returns:
        The concatenated text extracted from the PDF pages.
    """
    doc = fitz.open(pdf_path)

    text = ""

    for page in doc:
        text += page.get_text()

    return text


# if __name__ == "__main__":
#     pdf_path = "data/raw/CIA - 3 Applied Industrial IoT_ Report.pdf"

#     extracted_text = extract_text_from_pdf(pdf_path)

#     print(extracted_text[:2000])
