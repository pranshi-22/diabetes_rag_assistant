from pathlib import Path
import re


# ==========================================
# 1. Define folders
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FOLDER = PROJECT_ROOT / "data" / "knowledge_base" / "processed"
OUTPUT_FOLDER = PROJECT_ROOT / "data" / "knowledge_base" / "chunks"

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. Clean extracted text
# ==========================================

def clean_text(text):
    # Remove excessive whitespace
    text = re.sub(r"[ \t]+", " ", text)

    # Reduce excessive blank lines
    text = re.sub(r"\n\s*\n+", "\n\n", text)

    return text.strip()


# ==========================================
# 3. Create overlapping chunks
# ==========================================
#
# all-MiniLM-L6-v2 only reads the first 256 tokens of its input, so a
# chunk must stay below that or its tail is never embedded. About 1.25
# tokens per word in these documents, so 150 words is about 190 tokens.

CHUNK_WORDS = 150
OVERLAP_WORDS = 30

_BOILERPLATE = (
    "email updates", "last reviewed", "reviewed:", "page info",
    "sign up for", "minor edits", "https://", "www.", "copyright",
    "table of contents",
    # NIDDK clinical-trial promotion (not diabetes education content)
    "clinical trial", "clinical stud", "clinicaltrials.gov",
    "explaining the importance", "looking for participants",
)

# Browser "print to PDF" page header/footer that lands in the middle of
# sentences, e.g. "9/9/26, 12:25 PM Diabetes Overview - All Content - NIDDK 29/58"
_PAGE_HEADER = re.compile(
    r"\d{1,2}/\d{1,2}/\d{2,4},?\s+\d{1,2}:\d{2}\s*[AP]M\s+.{0,90}?\s\d{1,3}/\d{1,3}\b"
)


def looks_like_menu(sentence):
    """True for scraped website menus ("Symptoms & Causes Risk Factors ...")."""

    tokens = re.findall(r"[A-Za-z][A-Za-z']*", sentence)

    if len(tokens) < 6:
        return False

    capitalised = sum(1 for t in tokens[1:] if t[0].isupper())

    return capitalised / len(tokens) > 0.35


def split_sentences(text):

    text = re.sub(r"\s+", " ", text)

    # remove page headers BEFORE splitting so they cannot cut a sentence
    text = _PAGE_HEADER.sub(" ", text)

    sentences = re.split(r"(?<=[.!?])\s+", text)

    kept = []

    for sentence in sentences:

        sentence = sentence.strip()
        lowered = sentence.lower()

        if not sentence:
            continue

        if looks_like_menu(sentence):
            continue

        if any(marker in lowered for marker in _BOILERPLATE):
            continue

        kept.append(sentence)

    return kept


def create_chunks(text, chunk_size=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    """
    Group whole sentences into chunks of about `chunk_size` words.
    Each chunk starts with the last sentence(s) of the previous one
    (about `overlap` words) so facts are not cut in half.
    """

    sentences = split_sentences(text)

    chunks = []
    current = []
    current_words = 0

    for sentence in sentences:

        n = len(sentence.split())

        if current and current_words + n > chunk_size:

            chunks.append(" ".join(current))

            # carry over the tail of this chunk as overlap
            tail, tail_words = [], 0

            for previous in reversed(current):
                m = len(previous.split())
                if tail_words + m > overlap:
                    break
                tail.insert(0, previous)
                tail_words += m

            current, current_words = tail, tail_words

        current.append(sentence)
        current_words += n

    if current:
        chunks.append(" ".join(current))

    return chunks


# ==========================================
# 4. Process all text files
# ==========================================

def main():

    text_files = list(INPUT_FOLDER.glob("*.txt"))

    if not text_files:
        print("No text files found!")
        return

    print(f"Found {len(text_files)} text files.")

    total_chunks = 0

    for text_file in text_files:

        print("\n" + "=" * 60)
        print(f"Processing: {text_file.name}")
        print("=" * 60)

        text = text_file.read_text(encoding="utf-8")

        cleaned_text = clean_text(text)

        chunks = create_chunks(
            cleaned_text,
            chunk_size=CHUNK_WORDS,
            overlap=OVERLAP_WORDS
        )

        output_file = OUTPUT_FOLDER / f"{text_file.stem}_chunks.txt"

        with output_file.open("w", encoding="utf-8") as f:

            for i, chunk in enumerate(chunks, start=1):

                f.write(f"--- CHUNK {i} ---\n")
                f.write(chunk)
                f.write("\n\n")

        total_chunks += len(chunks)

        print(f"Characters before cleaning: {len(text):,}")
        print(f"Characters after cleaning: {len(cleaned_text):,}")
        print(f"Chunks created: {len(chunks):,}")
        print(f"Saved to: {output_file}")

    print("\n" + "=" * 60)
    print("CHUNKING COMPLETED")
    print("=" * 60)
    print(f"Total chunks created: {total_chunks:,}")


# ==========================================
# 5. Run
# ==========================================

if __name__ == "__main__":
    main()