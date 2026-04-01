import gradio as gr
from pdf import render_pdf_pages, split_pdf
from model import load_model, run_inference
from grouper import group_pages
import tempfile
import shutil
import os


DEFAULT_PROMPT = "Split this PDF by invoice number"

# One temp dir per server process. Contents replaced each run, wiped on shutdown.
_OUTPUT_DIR = tempfile.mkdtemp(prefix="pdf_splitter_")


def process_pdf(pdf_file, user_prompt: str, progress=gr.Progress()):
    """Process uploaded PDF and return (warnings_md, groups_json, file_outputs)."""
    if pdf_file is None:
        return "Upload a PDF to get started.", [], []

    if not user_prompt or not user_prompt.strip():
        return "⚠️ Please enter a splitting prompt.", [], []

    pdf_path = pdf_file.name

    try:
        page_dicts = render_pdf_pages(pdf_path, dpi=200)
    except FileNotFoundError:
        return "⚠️ Could not open PDF — file not found.", [], []
    except Exception as e:
        return f"⚠️ Could not read PDF: {e}", [], []

    total = len(page_dicts)
    if total == 0:
        return "⚠️ PDF contains no renderable pages.", [], []

    page_results = []
    warning_lines = []

    for i, page_dict in enumerate(page_dicts):
        page_num = page_dict["page"]
        progress((i + 1) / total, desc=f"Processing page {i + 1} of {total}")

        if page_dict["error"] is not None:
            warning_lines.append(f"⚠️ Page {page_num}: render failed — {page_dict['error']}")
            page_results.append({"page": page_num, "group": None})
            continue

        try:
            result = run_inference(page_dict["image"], page_num, user_prompt.strip())
            page_results.append(result)
        except Exception as e:
            warning_lines.append(f"⚠️ Page {page_num}: inference failed — {e}")
            page_results.append({"page": page_num, "group": None})

    groups = group_pages(page_results)

    # Wipe previous run's output, then write new split PDFs.
    for old_file in os.listdir(_OUTPUT_DIR):
        os.remove(os.path.join(_OUTPUT_DIR, old_file))

    named_groups = [g for g in groups if "group" in g]
    split_files = []

    if named_groups:
        pdf_bytes_by_group = split_pdf(pdf_path, named_groups)
        for label, pdf_bytes in pdf_bytes_by_group.items():
            safe_label = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)
            if not safe_label:
                safe_label = f"group_{len(split_files)}"
            # Handle collisions by appending a counter
            out_path = os.path.join(_OUTPUT_DIR, f"{safe_label}.pdf")
            counter = 1
            while os.path.exists(out_path):
                out_path = os.path.join(_OUTPUT_DIR, f"{safe_label}_{counter}.pdf")
                counter += 1
            try:
                with open(out_path, "wb") as pdf_out:
                    pdf_out.write(pdf_bytes)
                split_files.append(out_path)
            except OSError as e:
                warning_lines.append(f"⚠️ Could not write output for group '{label}': {e}")

    warnings_md = "\n".join(warning_lines) if warning_lines else ""
    return warnings_md, groups, split_files


with gr.Blocks(title="PDF Prompt Splitter") as demo:
    gr.Markdown("# PDF Prompt Splitter\nUpload a PDF and describe how to split it.")

    with gr.Row():
        with gr.Column(scale=1):
            pdf_input = gr.File(label="Upload PDF", file_types=[".pdf"])
            prompt_input = gr.Textbox(
                label="Splitting prompt",
                placeholder="e.g. Split by invoice number, Split by chapter, Split by department",
                value=DEFAULT_PROMPT,
                lines=2,
            )
            split_btn = gr.Button("Split PDF", variant="primary")
        with gr.Column(scale=1):
            warnings_box = gr.Markdown(label="Warnings")
            json_output = gr.JSON(label="Page Groups")
            file_output = gr.Files(label="Download Split PDFs")

    split_btn.click(
        fn=process_pdf,
        inputs=[pdf_input, prompt_input],
        outputs=[warnings_box, json_output, file_output],
        show_progress="full",
    )

if __name__ == "__main__":
    load_model()
    demo.launch()
