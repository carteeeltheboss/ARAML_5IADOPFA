"""Exercise the local app against the running llama-server with isolated test data."""

from pathlib import Path
import json
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
DECK_QUESTION = "Who is the academic supervisor listed on the title page of the presentation?"


def check_session(restarted: bool) -> None:
    from io import BytesIO
    from PIL import Image, ImageDraw, ImageFont
    from streamlit.testing.v1 import AppTest

    sys.path.insert(0, str(ROOT))
    app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=90).run()

    def send(question):
        app.chat_input[0].set_value(question).run()
        assert not app.exception, app.exception
        answer = app.session_state.messages[-1]
        assert not answer["error"], answer
        return answer

    def check_document(question, answer_text, source, page):
        answer = send(question)
        assert answer_text.casefold() in answer["content"].casefold(), answer
        assert any(c["source"] == source and c["page"] == page for c in answer["citations"]), answer

    if restarted:
        app.sidebar.radio[0].set_value("Auto (chat or documents)").run()
        check_document(DECK_QUESTION, "Kaoutar", "presentation.pdf", 1)
        assert any(event.content == {"action": "rag", "policy": "linucb"}
                   for event in app.session_state.events)
        next(button for button in app.sidebar.button if button.label == "Export preference pairs").click().run()
        pairs = Path(os.environ["ARAML_FEEDBACK_DB"]).with_name("prefs.jsonl").read_text(encoding="utf-8")
        assert json.loads(pairs)["chosen"] == "Workspace file created."
        print("Fresh process recovered the document index, routing feedback, and preference export.")
        return

    assert "144" in send("What is 12 times 12? Reply with only the number.")["content"]
    app.sidebar.radio[0].set_value("Ask documents").run()
    uploads = app.get("file_uploader")[0]
    uploads.upload("presentation.pdf", (ROOT / "tex/presentation.pdf").read_bytes(), "application/pdf")
    with Image.new("RGB", (1200, 220), "white") as image, BytesIO() as scan:
        ImageDraw.Draw(image).text(
            (45, 55), "The equipment locker code is RIVER NINE.",
            fill="black", font=ImageFont.load_default(size=38),
        )
        image.save(scan, format="PNG")
        uploads.upload("locker.png", scan.getvalue(), "image/png").run()
    next(button for button in app.button if button.label == "Index documents").click().run()
    assert not app.error, [error.value for error in app.error]
    check_document(DECK_QUESTION, "Kaoutar", "presentation.pdf", 1)
    [button for button in app.button if button.label == "Helpful"][-1].click().run()
    check_document("What is the equipment locker code?", "RIVER NINE", "locker.png", 1)
    assert "could not find" in send("What is the locker owner's telephone number?")["content"].lower()

    app.sidebar.radio[0].set_value("Workspace task").run()
    name = f"local-check-{uuid4().hex[:8]}.txt"
    target = ROOT / "data/workspace" / name
    try:
        send(f"Create the workspace file {name}. Write exactly the text ARAML-CHECK-144")
        assert target.read_text(encoding="utf-8").strip() == "ARAML-CHECK-144"
        app.text_area[-1].set_value("Workspace file created.")
        [button for button in app.button if button.label == "Save correction"][-1].click().run()
        assert not app.exception, app.exception
    finally:
        target.unlink(missing_ok=True)
    print("Live chat, PDF citations, image OCR, abstention, workspace action and feedback passed.")


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] in {"initial", "restarted"}:
        check_session(restarted=sys.argv[1] == "restarted")
    else:
        with TemporaryDirectory(prefix="araml-local-check-") as temp:
            env = dict(
                os.environ,
                LLAMA_SERVER_URL=os.getenv("LLAMA_SERVER_URL", "http://127.0.0.1:8080/v1"),
                ARAML_FEEDBACK_DB=str(Path(temp) / "feedback.db"),
                ARAML_CHROMA_DIR=str(Path(temp) / "chroma"),
            )
            for stage in ("initial", "restarted"):
                subprocess.run([sys.executable, __file__, stage], cwd=ROOT, env=env, check=True)
