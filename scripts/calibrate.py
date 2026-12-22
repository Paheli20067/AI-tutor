"""Print observed in-scope and out-of-scope scores to guide MIN_SIM tuning."""
import sys
import numpy as np
from app import chunker, extract, llm, rag

IN_SCOPE = ["How is sound produced?", "How is sound produced by a school bell?",
            "What happens when a stretched rubber band is plucked?", "How is the human voice produced?",
            "What activity does the chapter suggest about musical instruments?", "What are compression and rarefaction?",
            "What is an echo and how does it occur?", "How does sound from a vibrating object reach your ear?",
            "Why are sound waves called mechanical waves?", "Why are sound waves called longitudinal waves?",
            "What is the wavelength of a sound wave?", "What is frequency?",
            "What is the time period of a sound wave?", "How are pitch and frequency related?",
            "What is the speed of sound in air at zero degrees Celsius?", "What is the audible range for humans?"]
OUT_SCOPE = ["Who won the cricket world cup?", "How do I bake a cake?", "What is the capital of France?",
             "Explain photosynthesis", "Write a Python loop"]


def main(pdf_path: str) -> None:
    chunks = chunker.chunk_pages(extract.extract_pages(pdf_path))
    vectors = np.vstack([llm.embed(["search_document: " + c["text"] for c in chunks[i:i + 16]])
                         for i in range(0, len(chunks), 16)])
    def scores(questions):
        return [rag.retrieve(q, chunks, vectors)[1] for q in questions]
    inside, outside = scores(IN_SCOPE), scores(OUT_SCOPE)
    print("in-scope scores :", [round(x, 3) for x in inside])
    print("out-scope scores:", [round(x, 3) for x in outside])
    suggested = (min(inside) + max(outside)) / 2
    print(f"suggested midpoint threshold: {suggested:.3f}")
    print("separation:", "yes" if min(inside) > max(outside) else "no; inspect extraction/retrieval before tuning")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m scripts.calibrate Sound.pdf")
    main(sys.argv[1])
