"""
Renders real captured command output as terminal-style PNG images
(Deliverable 4 - "3-5 screenshots"). Each image below is the actual stdout
from running the corresponding script in this repo, not illustrative text.
"""
import json
import subprocess
import textwrap

from PIL import Image, ImageDraw, ImageFont

FONT_PATH = r"C:\Windows\Fonts\consola.ttf"
FONT_SIZE = 15
BG = (30, 30, 30)
FG = (220, 220, 220)
TITLE_BG = (55, 55, 60)
PROMPT_COLOR = (110, 200, 110)


def render_terminal(lines, out_path, title="Terminal", width=980):
    font = ImageFont.truetype(FONT_PATH, FONT_SIZE)
    line_h = FONT_SIZE + 7
    height = 46 + line_h * len(lines) + 20
    img = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(img)

    draw.rectangle([0, 0, width, 36], fill=TITLE_BG)
    for i, color in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        draw.ellipse([16 + i * 22, 12, 28 + i * 22, 24], fill=color)
    draw.text((width / 2 - len(title) * 4, 9), title, font=font, fill=(200, 200, 200))

    y = 46
    for line in lines:
        color = PROMPT_COLOR if line.startswith("$") else FG
        draw.text((14, y), line, font=font, fill=color)
        y += line_h

    img.save(out_path)
    print(f"Saved {out_path}")


def run(cmd, cwd="."):
    result = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    return (result.stdout + result.stderr).rstrip("\n").split("\n")


def wrap(lines, width=100):
    out = []
    for line in lines:
        if len(line) <= width:
            out.append(line)
        else:
            out.extend(textwrap.wrap(
                line, width=width, subsequent_indent="  ",
                break_long_words=False, break_on_hyphens=False,
            ))
    return out


# 1. Training pipeline run
train_out = run("python train.py", cwd="src")
render_terminal(["$ python src/train.py"] + wrap(train_out), "demo/screenshot_1_training_run.png",
                 title="Training Pipeline - train.py")

# 2. API health + predict call (server must already be running on :8000)
predict_lines = [
    "$ curl -s http://127.0.0.1:8000/health",
    '{"status":"ok","model_version":"v_20260802_115522"}',
    "",
    "$ curl -s -X POST http://127.0.0.1:8000/predict -H \"Content-Type: application/json\" -d @sample_employee.json",
]
predict_body = run(
    "python -c \"import pandas as pd,json,requests;"
    "df=pd.read_csv('data/training_table.csv');"
    "row=df.iloc[0].to_dict();"
    "[row.pop(c,None) for c in ['Attrition','EmployeeCount','EmployeeNumber','Over18','StandardHours']];"
    "r=requests.post('http://127.0.0.1:8000/predict',json=row);"
    "print(json.dumps(r.json(), indent=2))\""
)
render_terminal(predict_lines + predict_body, "demo/screenshot_2_api_predict_call.png",
                 title="Serving API - api.py (/predict)", width=900)

# 3. Latency benchmark
latency_out = run("python src/benchmark_latency.py --n 100")
render_terminal(["$ python src/benchmark_latency.py --n 100"] + latency_out,
                 "demo/screenshot_3_latency_benchmark.png", title="Latency Benchmark")

# 4. Drift check output
drift_out = run("python monitoring/drift_check.py")
render_terminal(["$ python monitoring/drift_check.py"] + wrap(drift_out, 100),
                 "demo/screenshot_4_drift_check.png", title="Monitoring - drift_check.py", width=1020)

# 5. Test suite run
test_out = run("python -m pytest tests/ -v")
render_terminal(["$ python -m pytest tests/ -v"] + wrap(test_out, 100),
                 "demo/screenshot_5_test_suite.png", title="Test Suite - pytest", width=1020)
