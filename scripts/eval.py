"""Run the golden set: python -m scripts.eval Sound.pdf"""
import json
import sys
import numpy as np
from app import chunker, extract, images, llm, rag


def main(pdf_path: str) -> None:
    chunks = chunker.chunk_pages(extract.extract_pages(pdf_path))
    vectors = np.vstack([llm.embed(["search_document: " + c["text"] for c in chunks[i:i + 16]])
                         for i in range(0, len(chunks), 16)])
    gold = json.loads((__import__("pathlib").Path(__file__).resolve().parents[1] / "tests/golden.json").read_text())
    items = images.load_images()
    image_vectors = images.build_image_index(items)
    answers_ok = images_ok = 0
    print(f"{'question':48} {'score':>6} {'answer':>8} {'image':>8}")
    for item in gold:
        result = rag.answer(item["q"], chunks, vectors)
        image = images.pick_image(item["q"], result["answer"], items, image_vectors, result["grounded"])
        image_id = image.get("id") if image else None
        expected_refusal = item.get("expect_refusal", False)
        required = item.get("expect_words", [])
        alternatives = item.get("expect_any_words", [])
        words_ok = all(word.lower() in result["answer"].lower() for word in required)
        if alternatives:
            words_ok = words_ok and any(word.lower() in result["answer"].lower() for word in alternatives)
        answer_ok = (not result["grounded"]) if expected_refusal else result["grounded"] and words_ok
        image_ok = image_id == item.get("expect_image")
        answers_ok += answer_ok
        images_ok += image_ok
        print(f"{item['q'][:48]:48} {result['top_score']:6.3f} {str(answer_ok):>8} {str(image_ok):>8}")
        if not answer_ok:
            print(f"  expected: {'refusal' if expected_refusal else (required, alternatives)}; "
                  f"grounded={result['grounded']}; answer={result['answer'][:350]!r}")
        if not image_ok:
            print(f"  expected image={item.get('expect_image')!r}; got {image_id!r}")
    n = len(gold)
    print(f"answer checks: {answers_ok}/{n} ({answers_ok / n:.1%}); image checks: {images_ok}/{n} ({images_ok / n:.1%})")
    print("These are results for this run/model; fake mode is plumbing-only and not a quality evaluation.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m scripts.eval Sound.pdf")
    main(sys.argv[1])
