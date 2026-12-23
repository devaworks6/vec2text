from quicksand import quicksand

MAX_BYTES = 200 * 1024 * 1024  # 200 MB
SCAN_TIMEOUT = 300
MAX_TOTAL_EXTRACTED_BYTES = 512 * 1024 * 1024
MAX_CAPTURED_BYTES = 256 * 1024 * 1024

class ScanError(Exception):
    """The file could not be scanned. Never treat this as clean."""

def quicksand_scan(data: bytes):
    try:
        qs = quicksand(
            data,
            timeout=SCAN_TIMEOUT,
            strings=True,
            max_total_bytes=MAX_TOTAL_EXTRACTED_BYTES,
            max_captured_bytes=MAX_CAPTURED_BYTES,
        )

        qs.process()
        results = qs.results
    except Exception as error:
        raise ScanError("QuickSand analysis failed") from error

    if not isinstance(results, dict):
        raise ScanError("Invalid QuickSand results")

    required_fields = ("score", "rating", "risk", "results")

    if any(field not in results for field in required_fields):
        raise ScanError("Incomplete QuickSand results")

    score = results["score"]
    rating = results["rating"]
    risk = results["risk"]
    detections = results["results"]

    if not isinstance(score, (int, float)) or score < 0:
        raise ScanError("Invalid QuickSand score")

    return {
        "score": score,
        "rating": rating,
        "risk": risk,
        "detections": detections
    }


def scan_file(filename: str, data: bytes):

    if not data:
        return "rejected", "Empty file"

    if len(data) > MAX_BYTES:
        return "rejected", "File is larger than 200 MB"

    if not filename.lower().endswith(".pdf"):
        return "rejected", "Not a PDF file"

    if not data.startswith(b"%PDF-"):
        return "rejected", "Invalid PDF signature"

    result = quicksand_scan(data)

    score = result["score"]
    rating = result["rating"]
    risk = result["risk"]
    detections = result["detections"]
    extraction_limits_reached = any(
        detection.get("rule") == "extraction_limits_reached"
        for detection in detections.get("root", [])
        if isinstance(detection, dict)
    )

    detail = {
        "score": score,
        "rating": rating,
        "risk": risk,
        "detections": detections
    }

    if extraction_limits_reached:
        return "incomplete", detail

    if rating == 3:
        return "infected", detail

    if rating == 2:
        return "suspicious", detail

    if rating == 1:
        return "suspicious", detail

    if rating == 0 and score == 0:
        return "clean", None

    raise ScanError("Unknown QuickSand risk rating")
