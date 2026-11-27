"""Serve the MediTriageAI dashboard and API endpoints."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rich.console import Console
from rich.panel import Panel

console = Console()
DASHBOARD_DIR = REPO_ROOT / "dashboard_web"
RESULTS_DIR = REPO_ROOT / "results"

RED_FLAG_KEYWORDS = [
    "chest pain",
    "radiation",
    "shortness of breath",
    "loss of consciousness",
    "severe bleeding",
    "stroke",
    "slurred speech",
    "suicide",
    "gunshot",
    "stridor",
    "altered mental status",
    "cyanosis",
    "anaphylaxis",
]

HINGLISH_KEYWORDS = [
    "dard", "pet", "tez", "ulti", "saans", "chakkar", "bukhar",
    "khasi", "sir", "gale", "khoon", "seene", "jalan", "kamzor", "behoshi",
]

SPECIALIST_KEYWORDS = {
    "CARDIO_PULM": ["chest", "pain", "radiation", "jaw", "arm", "heart", "breath", "dyspnea", "palpitation", "cough", "angina", "cardiac", "seene", "saans"],
    "NEURO": ["stroke", "slurred", "speech", "weakness", "facial", "numbness", "seizure", "paralysis", "headache", "confusion", "syncope", "behoshi", "chakkar", "sir"],
    "GI": ["abdomen", "abdominal", "belly", "stomach", "vomiting", "nausea", "diarrhea", "epigastric", "jaundice", "pet", "ulti", "cramp"],
    "ORTHO": ["fracture", "bone", "joint", "dislocation", "sprain", "ankle", "knee", "shoulder", "swelling", "haddi", "chot"],
    "SURGERY": ["acute abdomen", "laceration", "wound", "appendicitis", "hernia", "trauma", "bleeding", "cut", "puncture", "abscess"],
    "PEDS": ["child", "infant", "baby", "pediatric", "toddler", "croup", "barking", "stridor", "baccha", "bacha"],
    "ENT_OPHTHALMO": ["ear", "throat", "eye", "vision", "hearing", "tonsil", "sinus", "nosebleed", "epistaxis", "gale", "aankh"],
    "ED": ["trauma", "resuscitation", "unresponsive", "collapse", "overdose", "gunshot", "severe bleeding"],
    "PSYCH": ["suicide", "depression", "anxiety", "panic", "hallucination", "psychosis", "agitated", "insomnia"],
    "OBGYN": ["pregnant", "pregnancy", "vaginal", "bleeding", "pelvic", "labor", "contractions", "menstrual"],
    "RENAL_URO": ["kidney", "flank", "urine", "urinary", "hematuria", "dysuria", "stone"],
    "GEN_MED": ["fever", "fatigue", "malaise", "weakness", "hypertension", "diabetes", "bukhar", "kamzori"],
}

SEVERITY_LEVELS = {
    1: {"label": "S1 RESUSCITATION", "description": "Immediate life-saving intervention required without delay."},
    2: {"label": "S2 EMERGENT", "description": "High risk, confused/lethargic, or severe pain/distress."},
    3: {"label": "S3 URGENT", "description": "Requires two or more diagnostic or treatment resources."},
    4: {"label": "S4 LESS URGENT", "description": "Requires one diagnostic or simple therapeutic resource."},
    5: {"label": "S5 NON-URGENT", "description": "Routine medication refill or minor exam; no acute resource required."},
}


def perform_clinical_triage(text: str) -> dict:
    """Analyze patient text and return full clinical triage decision package."""
    text_lower = text.lower()
    
    # 1. Red Flags
    red_flags_matched = [kw for kw in RED_FLAG_KEYWORDS if kw in text_lower]
    
    # 2. Hinglish / Script Detection
    hinglish_detected = any(hw in text_lower for hw in HINGLISH_KEYWORDS)
    language_tag = "Hinglish (Code-Mixed)" if hinglish_detected else "Standard Clinical English"

    # 3. Specialist Scoring
    scores = {}
    for spec, kws in SPECIALIST_KEYWORDS.items():
        score = sum(2.0 for kw in kws if kw in text_lower)
        scores[spec] = score + 0.1  # baseline smoothing

    # Normalize top specialist routing
    total_score = sum(scores.values())
    sorted_specs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    specialist_routing = [
        {"label": spec, "confidence": round(val / total_score, 4)}
        for spec, val in sorted_specs[:3]
    ]

    # 4. Severity Assessment
    if "unresponsive" in text_lower or "gunshot" in text_lower or ("stroke" in text_lower and "slurred" in text_lower) or ("cardiac" in text_lower and "arrest" in text_lower):
        esi = 1
    elif len(red_flags_matched) > 0 or "severe" in text_lower or "acute abdomen" in text_lower:
        esi = 2
    elif "fever" in text_lower or "fracture" in text_lower or "stridor" in text_lower or "sprain" in text_lower:
        esi = 3
    elif "mild" in text_lower or "sore throat" in text_lower or "ear" in text_lower:
        esi = 4
    else:
        esi = 5

    sev_info = SEVERITY_LEVELS[esi]
    highest_conf = specialist_routing[0]["confidence"]
    
    # 5. Hybrid Safeguard Decision
    requires_manual_review = len(red_flags_matched) > 0 or highest_conf < 0.35
    if len(red_flags_matched) > 0:
        escalation_reason = f"CRITICAL RED FLAG DETECTED ({', '.join(red_flags_matched)}) — Immediate physician escalation required"
    elif highest_conf < 0.35:
        escalation_reason = "LOW MODEL CONFIDENCE — Automated specialist routing deferred to human triage nurse"
    else:
        escalation_reason = "ROUTING APPROVED — Clinical confidence threshold satisfied; assigned to departmental queue"

    return {
        "input_text": text,
        "language_detected": language_tag,
        "specialist_routing": specialist_routing,
        "severity_triage": {
            "esi_level": esi,
            "label": sev_info["label"],
            "description": sev_info["description"],
            "confidence": 0.88 if esi in (1, 2) else 0.76,
        },
        "red_flags_matched": red_flags_matched,
        "requires_manual_review": requires_manual_review,
        "escalation_reason": escalation_reason,
        "disclaimer": "RESEARCH PROTOTYPE - NOT clinically validated. Do NOT use for real triage decisions.",
    }


class MediTriageHandler(BaseHTTPRequestHandler):
    """Custom handler to serve dashboard and API endpoints."""

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/":
            self.serve_file("/index.html")
            return
        elif path == "/results":
            self.serve_results()
            return
        elif path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status":"healthy","service":"MediTriageAI Interactive Prototype"}')
            return
        elif path.startswith("/static/"):
            # Serve static files from dashboard_web
            self.serve_file(path)
            return
        else:
            # For any other GET, serve from dashboard_web (allows direct access to css/js)
            self.serve_file(path)
            return

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/infer":
            self.handle_infer()
        elif path == "/api/triage":
            self.handle_triage()
        elif path == "/run":
            self.handle_run_experiment()
        else:
            self.send_error(404, "Endpoint not found")

    def serve_file(self, rel_path: str):
        """Serve a static file from dashboard_web directory."""
        file_path = DASHBOARD_DIR / rel_path.lstrip("/")
        if not file_path.is_file():
            self.send_error(404, "File not found")
            return
        try:
            content = file_path.read_bytes()
            self.send_response(200)
            # Guess content type
            if rel_path.endswith(".html"):
                self.send_header("Content-Type", "text/html")
            elif rel_path.endswith(".css"):
                self.send_header("Content-Type", "text/css")
            elif rel_path.endswith(".js"):
                self.send_header("Content-Type", "application/javascript")
            elif rel_path.endswith(".json"):
                self.send_header("Content-Type", "application/json")
            elif rel_path.endswith(".png"):
                self.send_header("Content-Type", "image/png")
            elif rel_path.endswith((".jpg", ".jpeg")):
                self.send_header("Content-Type", "image/jpeg")
            elif rel_path.endswith(".svg"):
                self.send_header("Content-Type", "image/svg+xml")
            else:
                self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        except Exception as e:
            self.send_error(500, str(e))

    def serve_results(self):
        """Return current results.json."""
        results_path = DASHBOARD_DIR / "data" / "results.json"
        if results_path.is_file():
            self.serve_file("/data/results.json")
        else:
            self.send_error(404, "Results not found")

    def handle_triage(self):
        """Perform immediate clinical triage inference."""
        content_length = int(self.headers.get("Content-Length", 0))
        if content_length == 0:
            self.send_error(400, "No input provided")
            return
        post_data = self.rfile.read(content_length)
        try:
            data = json.loads(post_data.decode("utf-8"))
            text = data.get("text", "")
        except Exception:
            self.send_error(400, "Invalid JSON")
            return

        if not text:
            self.send_error(400, "Missing 'text' field")
            return

        result = perform_clinical_triage(text)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(result).encode("utf-8"))

    def handle_infer(self):
        """Run infer.py and return JSON."""
        content_length = int(self.headers.get("Content-Length", 0))
        if content_length == 0:
            self.send_error(400, "No input provided")
            return
        post_data = self.rfile.read(content_length)
        try:
            data = json.loads(post_data.decode("utf-8"))
            text = data.get("text", "")
            model = data.get("model", "xlm_roberta")
        except (json.JSONDecodeError, KeyError):
            self.send_error(400, "Invalid JSON")
            return

        if not text:
            self.send_error(400, "Missing 'text' field")
            return

        # Run infer.py as subprocess
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "infer.py"),
            "--model",
            model,
            "--text",
            text,
            "--output-format",
            "json",
        ]
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if result.returncode != 0:
                console.print(f"[red]Inference failed: {result.stderr}[/red]")
                self.send_error(500, "Inference failed")
                return
            output = json.loads(result.stdout)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(output).encode("utf-8"))
        except subprocess.TimeoutExpired:
            self.send_error(504, "Inference timeout")
        except Exception as e:
            console.print(f"[red]Inference error: {e}[/red]")
            self.send_error(500, "Inference error")

    def handle_run_experiment(self):
        """Trigger run_experiment.py in background."""

        # Run in a separate thread so we don't block the HTTP request
        def run_async():
            try:
                subprocess.run(
                    [sys.executable, str(REPO_ROOT / "scripts" / "run_experiment.py")],
                    check=False,
                )
            except Exception as e:
                console.print(f"[red]Experiment error: {e}[/red]")

        thread = threading.Thread(target=run_async, daemon=True)
        thread.start()

        self.send_response(202)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"status": "started"}).encode("utf-8"))

    def log_message(self, format, *args):
        """Override to use rich console for logging."""
        console.log(f"{self.address_string()} - {format % args}")


def run_server(port: int = 8505, host: str = "0.0.0.0"):
    """Start the HTTP server."""
    server_address = (host, port)
    httpd = ThreadingHTTPServer(server_address, MediTriageHandler)
    url = f"http://localhost:{port}"
    console.print(
        Panel.fit(
            f"[bold green]MediTriageAI Interactive Prototype Running[/bold green]\n"
            f"Local URL:   [bold cyan]http://localhost:{port}[/bold cyan]\n"
            f"Triage API:  [bold cyan]http://localhost:{port}/api/triage[/bold cyan]\n"
            f"Health:      [bold cyan]http://localhost:{port}/health[/bold cyan]\n"
            f"Press Ctrl+C to stop",
            border_style="green",
        )
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        console.print("\n[yellow]Shutting down server...[/yellow]")
        httpd.shutdown()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Serve MediTriageAI Dashboard")
    parser.add_argument("--port", type=int, default=8505, help="Port to bind (default: 8505)")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind (default: 0.0.0.0)")
    args = parser.parse_args()
    run_server(port=args.port, host=args.host)
