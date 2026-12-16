"""PDF Extractor: send a scanned PDF + instructions.txt to the Ursinus AI API,
show the returned OCR text, and run the regex processor to total each item."""

import base64
import os
import queue
import re
import threading
from collections import defaultdict
from pathlib import Path
from run import llama_debate

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext

import pymupdf
import requests

# Drag-and-drop
try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    _DND_AVAILABLE = True
except Exception:
    _DND_AVAILABLE = False

BASE_URL = "https://ursinus.ai/api/v1"
MODEL = "cloudflare_ai_gateway.anthropic/claude-opus-5"
API_KEY_ENV = "URSINUS_API_KEY"
RENDER_DPI = 200
MAX_TOKENS = 16000
TIMEOUT = 900


# API extraction

def render_pages(pdf_path, dpi=RENDER_DPI):
    scale = dpi / 72
    with pymupdf.open(pdf_path) as doc:
        if doc.page_count == 0:
            raise ValueError("PDF has no pages.")
        for page in doc:
            yield page.get_pixmap(matrix=pymupdf.Matrix(scale, scale)).tobytes("png")


def build_messages(instructions, page_images):
    content = [{"type": "text", "text": instructions}]
    for index, png in enumerate(page_images, start=1):
        b64 = base64.b64encode(png).decode()
        content.append({"type": "text", "text": f"--- Page {index} ---"})
        content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
        )
    return [{"role": "user", "content": content}]


def call_api(api_key, messages):
    response = requests.post(
        f"{BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": MODEL, "max_tokens": MAX_TOKENS, "messages": messages},
        timeout=TIMEOUT,
    )
    if response.status_code != 200:
        raise RuntimeError(f"API returned {response.status_code}: {response.text[:400]}")
    return response.json()["choices"][0]["message"]["content"]


def clean_output(text):
    lines = text.strip().splitlines()
    if lines and lines[0].lstrip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip() + "\n"


def extract_with_api(pdf_path, instructions_path, api_key=None):
    if api_key is None:
        api_key = os.environ.get(API_KEY_ENV)
    if not api_key:
        raise RuntimeError(f"Environment variable {API_KEY_ENV} is not set.")
    pages = list(render_pages(pdf_path))
    instructions = Path(instructions_path).read_text(encoding="utf-8")
    return clean_output(call_api(api_key, build_messages(instructions, pages))), len(pages)


# Regex processor

ocr_text = """

"""

# Expected cell labels
CELLS = """
A B C D E F G H I J K L M N O P Q R S T U V W X Y Z
AA BB CC DD EE FF GG HH II JJ KK LL MM NN OO PP QQ RR SS TT UU VV WW XX YY ZZ
""".split()

# Expected table row:
# CELL  UPC          DESCRIPTION...       QTY
# Example: BB 16500080145 OAD MEN TAB 200CT 2
row_pattern = re.compile(
    r"^\s*([A-Z]{1,2}|PP)\s+"
    r"(\d{11})\s+"
    r"(.+?)\s+"
    r"(\d+)\s*$"
)


def parse_ocr_text(text):

    """Parse OCR text and return (totals, details, unmatched_lines).

    totals maps each cell label to its summed quantity.
    details maps each cell label to its (upc, description) as first seen.
    unmatched_lines holds table-like lines that didn't match the expected
    row format.
    """

    totals = defaultdict(int, {cell: 0 for cell in CELLS})
    details = {}
    unmatched_lines = []

    for line in text.splitlines():
        match = row_pattern.match(line)
        if match:
            cell, upc, description, qty = match.groups()
            totals[cell] += int(qty)
            details.setdefault(cell, (upc, " ".join(description.split())))
        elif re.search(r"\b(?:\d{11})\b", line):
            # Helps identify OCR table rows that didn't match the grammar.
            unmatched_lines.append(line)

    return totals, details, unmatched_lines


def build_quantities(totals):
    quantities = dict(totals)

    # Dynamic value assignment: quantities["A"], quantities["BB"], etc.
    for cell, qty in quantities.items():
        globals()[f"qty_{cell}"] = qty

    return quantities


def format_totals(totals, details, unmatched_lines):
    lines = ["Totals by cell:"]
    any_printed = False
    grand_total = 0
    # Known labels first, then any unexpected ones so they can't go unnoticed.
    extras = [c for c in totals if c not in CELLS]
    for cell in CELLS + sorted(extras):
        qty = totals.get(cell, 0)
        if qty == 0:
            # Skips totals equal to zero.
            continue
        upc, description = details.get(cell, ("", ""))
        lines.append(f"{cell:<3} {upc:<12} {description:<42} {qty}")
        grand_total += qty
        any_printed = True

    if not any_printed:
        lines.append("(no non-zero totals)")
    else:
        lines.append("")
        lines.append(f"Distinct cells: {sum(1 for q in totals.values() if q)}")
        lines.append(f"Total pieces:   {grand_total}")

    if unmatched_lines:
        lines.append("")
        lines.append("Possible OCR rows needing review:")
        lines.extend(unmatched_lines)

    return "\n".join(lines)


def run_parse(text):
    totals, details, unmatched_lines = parse_ocr_text(text)
    quantities = build_quantities(totals)
    report = format_totals(totals, details, unmatched_lines)
    return totals, quantities, report


# GUI

class PDFExtractorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("PDF Extractor")
        self.root.geometry("980x820")

        # The field called ocr_text (kept in sync with the widget).
        self.ocr_text = ocr_text
        self.totals = defaultdict(int, {cell: 0 for cell in CELLS})
        self.quantities = {}
        self.unmatched_lines = []
        self.events = queue.Queue()
        self.debate_displayed = threading.Event()

        self.pdf_path = tk.StringVar()
        self.instructions_path = tk.StringVar()
        self.api_key = tk.StringVar(value=os.environ.get(API_KEY_ENV, ""))
        self.status = tk.StringVar(value="Select a PDF to begin.")

        default_instructions = Path(__file__).resolve().parent / "instructions.txt"
        if default_instructions.exists():
            self.instructions_path.set(str(default_instructions))

        self._build_ui()
        self._refresh_display()
        self.root.after(100, self._drain_events)

    def _build_ui(self):
        # Drop zone / file pickers
        top = ttk.Frame(self.root, padding=10)
        top.pack(fill=tk.X)

        self.drop_label = ttk.Label(
            top,
            text="Drop a PDF here, or click Browse to select a PDF",
            anchor=tk.CENTER,
            relief="groove",
            padding=16,
        )
        self.drop_label.pack(fill=tk.X, pady=(0, 8))

        paths = ttk.Frame(top)
        paths.pack(fill=tk.X)
        paths.columnconfigure(1, weight=1)

        ttk.Label(paths, text="PDF file:").grid(row=0, column=0, sticky=tk.W, pady=3)
        ttk.Entry(paths, textvariable=self.pdf_path).grid(row=0, column=1, sticky=tk.EW, padx=8)
        ttk.Button(paths, text="Browse PDF...", command=self.browse_pdf).grid(row=0, column=2)

        ttk.Label(paths, text="Instructions:").grid(row=1, column=0, sticky=tk.W, pady=3)
        ttk.Entry(paths, textvariable=self.instructions_path).grid(row=1, column=1, sticky=tk.EW, padx=8)
        ttk.Button(paths, text="Browse...", command=self.browse_instructions).grid(row=1, column=2)

        ttk.Label(paths, text=API_KEY_ENV + ":").grid(row=2, column=0, sticky=tk.W, pady=3)
        self.api_key_entry = ttk.Entry(paths, textvariable=self.api_key, width=64, show="*")
        self.api_key_entry.grid(row=2, column=1, sticky=tk.EW, padx=8)
        self._api_key_visible = False
        ttk.Button(paths, text="Show", command=self._toggle_api_key).grid(row=2, column=2)

        btn_frame = ttk.Frame(top)
        btn_frame.pack(fill=tk.X, pady=(8, 0))
        self.run_button = ttk.Button(btn_frame, text="Extract with AI", command=self.start_extract)
        self.run_button.pack(side=tk.LEFT)
        ttk.Button(btn_frame, text="Re-scan Text", command=self.reparse_from_field).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Save Text...", command=self.save_text).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Clear", command=self.clear).pack(side=tk.LEFT, padx=5)

        self.progress = ttk.Progressbar(top, mode="indeterminate")
        self.progress.pack(fill=tk.X, pady=(8, 4))

        ttk.Label(top, textvariable=self.status, anchor=tk.W, foreground="gray40").pack(fill=tk.X)

        # Middle: scanned text field
        mid = ttk.Frame(self.root, padding=10)
        mid.pack(fill=tk.BOTH, expand=True)

        ttk.Label(mid, text="Scanned Text (OCR result from the model / editable):").pack(anchor=tk.W)
        self.ocr_text_widget = scrolledtext.ScrolledText(mid, width=110, height=10, wrap=tk.NONE)
        self.ocr_text_widget.pack(fill=tk.BOTH, expand=True, pady=(5, 0))

        # Bottom: totals
        bottom = ttk.Frame(self.root, padding=10)
        bottom.pack(fill=tk.BOTH, expand=True)

        ttk.Label(bottom, text="Results (totals equal to zero are not printed):").pack(anchor=tk.W)
        self.result_widget = scrolledtext.ScrolledText(bottom, width=110, height=10, wrap=tk.NONE)
        self.result_widget.pack(fill=tk.BOTH, expand=True, pady=(5, 0))

        # End: debate results
        end = ttk.Frame(self.root, padding=10)
        end.pack(fill=tk.BOTH, expand=True)
        
        
        ttk.Label(end, text="Debate Results:").pack(anchor=tk.W, pady=(10, 0))
        self.swarm_widget = scrolledtext.ScrolledText(end, width=110, height=8, wrap=tk.WORD)
        self.swarm_widget.pack(fill=tk.BOTH, expand=True, pady=(5, 0))

        # Drag-and-drop function
        if _DND_AVAILABLE:
            self.root.drop_target_register(DND_FILES)
            self.root.dnd_bind("<<Drop>>", self.on_drop)
        else:
            self.drop_label.configure(
                text="Drop a PDF here (drag-and-drop unavailable; install tkinterdnd2), or click Browse"
            )

    # Actions
    def set_ocr_text(self, text):
        self.ocr_text = text
        globals()["ocr_text"] = text
        self.ocr_text_widget.delete("1.0", tk.END)
        self.ocr_text_widget.insert(tk.END, text)

    def _toggle_api_key(self):
        self._api_key_visible = not self._api_key_visible
        self.api_key_entry.configure(show="" if self._api_key_visible else "*")

    def on_drop(self, event):
        path = self._normalize_drop_data(event.data)
        if path:
            self.pdf_path.set(path)
            self.status.set("Ready.")
            self.start_extract()

    @staticmethod
    def _normalize_drop_data(data):
        if not data:
            return None
        data = data.strip()
        if data.startswith("{") and data.endswith("}"):
            data = data[1:-1]
        return data.split()[0] if data.split() else None

    def browse_pdf(self):
        path = filedialog.askopenfilename(
            title="Select PDF",
            filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")],
        )
        if path:
            self.pdf_path.set(path)
            self.status.set("Ready.")

    def browse_instructions(self):
        path = filedialog.askopenfilename(
            title="Select instructions file",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
        )
        if path:
            self.instructions_path.set(path)

    def start_extract(self):
        pdf = self.pdf_path.get().strip()
        instructions = self.instructions_path.get().strip()

        if not pdf or not Path(pdf).is_file():
            messagebox.showerror("Missing PDF", "Choose a PDF file first.")
            return
        if not instructions or not Path(instructions).is_file():
            messagebox.showerror("Missing instructions", "Choose an instructions.txt file.")
            return

        self.run_button.state(["disabled"])
        self.progress.start(12)
        api_key = self.api_key.get().strip() or os.environ.get(API_KEY_ENV, "")
        if not api_key:
            self.progress.stop()
            self.run_button.state(["!disabled"])
            messagebox.showerror("Missing API key", f"Enter your {API_KEY_ENV} or set the environment variable.")
            return
        threading.Thread(target=self._worker, args=(pdf, instructions, api_key), daemon=True).start()
   
    def _worker(self, pdf, instructions_file, api_key):
        try:
            self.events.put(
                ("status", "Rendering pages and sending to the model...")
            )
            
            text, page_count = extract_with_api(
                pdf, instructions_file, api_key
            )
        
            # Send extracted text to the GUI.
            self.events.put(("extracted", (text, page_count)))
        
        except Exception as exc:
            self.events.put(("error", str(exc)))

    def _drain_events(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                
                if kind == "status":
                    self.status.set(payload)
                
                elif kind == "extracted":
                    text, page_count = payload
                
                    self.set_ocr_text(text)
                    self._refresh_display()
                
                    rows = len([
                        line for line in text.splitlines()
                        if line.strip()
                    ])
                
                    self.status.set(
                        f"Read {page_count} page(s); "
                        f"{rows} row(s) returned. Starting debate..."
                    )
                
                    # Display the working message.
                    self.swarm_widget.delete("1.0", tk.END)
                    self.swarm_widget.insert(
                        tk.END,
                        "Working..."
                    )
                
                    # Start the debate AFTER Tkinter gets a chance to display it.
                    self.root.after(200, self._start_debate, text)
                
                elif kind == "debate_done":
                    self.swarm_widget.delete("1.0", tk.END)
                    self.swarm_widget.insert(tk.END, payload)
                
                elif kind == "debate_error":
                    self.swarm_widget.delete("1.0", tk.END)
                    self.swarm_widget.insert(
                        tk.END,
                        f"Debate failed:\n\n{payload}"
                    )
                
                elif kind == "finished":
                    self.progress.stop()
                    self.run_button.state(["!disabled"])
                    self.status.set("Extraction and debate complete.")
    
                elif kind == "error":
                    self.progress.stop()
                    self.run_button.state(["!disabled"])
                    self.status.set("Failed.")
                    messagebox.showerror("Error", payload)
    
        except queue.Empty:
            pass
    
        self.root.after(100, self._drain_events)

    def _start_debate(self, text):
        """Start the debate after the GUI has displayed Working..."""
        threading.Thread(
            target=self._debate_worker,
            args=(text,),
            daemon=True
        ).start()

    def _debate_worker(self, text):
        """Run the agent debate in the background."""
        try:
            debate_result = llama_debate(text)
            
            # Display only the final answer.
            if "ANSWER:" in str(debate_result):
                debate_result = str(debate_result).split("ANSWER:", 1)[-1].strip()
            # Remove debate model call count.
            if "DEBATE MODEL CALLS" in str(debate_result):
                debate_result = str(debate_result).split("DEBATE MODEL CALLS", 1)[0].strip()
            
            self.events.put(("debate_done", str(debate_result)))
        
        except Exception as exc:
            self.events.put(("debate_error", str(exc)))
        
        finally:
            self.events.put(("finished", None))

    
    def reparse_from_field(self):
        # Get the text currently in the OCR box
        self.ocr_text = self.ocr_text_widget.get("1.0", tk.END)
        globals()["ocr_text"] = self.ocr_text
        
        # Update quantity totals
        self._refresh_display()
        
        # Clear previous debate results
        self.swarm_widget.delete("1.0", tk.END)
        
        # Display working message
        self.swarm_widget.insert(
            tk.END,
            "Working..."
        )
        
        self.status.set("Starting agent debate...")
        
        # Start debate after GUI displays the message
        self.root.after(
            200,
            self._start_debate,
            self.ocr_text
        )

    def save_text(self):
        text = self.ocr_text_widget.get("1.0", tk.END).strip()
        if not text:
            messagebox.showerror("Nothing to save", "The scanned text field is empty.")
            return
        pdf = self.pdf_path.get().strip()
        save_path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            initialfile=(Path(pdf).stem + "_items.txt") if pdf else "items.txt",
            initialdir=str(Path(pdf).parent) if pdf else None,
            filetypes=[("Text files", "*.txt")],
        )
        if not save_path:
            return
        Path(save_path).write_text(text + "\n", encoding="utf-8", newline="\r\n")
        self.status.set(f"Saved to {save_path}")

    def clear(self):
        self.ocr_text = ""
        globals()["ocr_text"] = ""
        self.ocr_text_widget.delete("1.0", tk.END)
        self.result_widget.delete("1.0", tk.END)
        self.totals = defaultdict(int, {cell: 0 for cell in CELLS})
        self.quantities = {}
        self.unmatched_lines = []
        self.status.set("Cleared.")
        self.swarm_widget.delete("1.0", tk.END)

    # -- display ---------------------------------------------------------
    def _refresh_display(self):
        self.totals, self.quantities, report = run_parse(self.ocr_text)
        self.result_widget.delete("1.0", tk.END)
        self.result_widget.insert(tk.END, report)


def main():
    if _DND_AVAILABLE:
        root = TkinterDnD.Tk()
    else:
        root = tk.Tk()
    PDFExtractorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
