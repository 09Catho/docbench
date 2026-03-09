import json
import os
from jinja2 import Environment, FileSystemLoader
from docbench.runner import BenchmarkResult

class ReportGenerator:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        template_dir = os.path.join(os.path.dirname(__file__), "templates")
        self.env = Environment(loader=FileSystemLoader(template_dir))

    def generate_json(self, result: BenchmarkResult) -> str:
        filepath = os.path.join(self.output_dir, "docbench_results.json")
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(result.model_dump_json(indent=2))
        return filepath

    def generate_html(self, result: BenchmarkResult) -> str:
        template = self.env.get_template("dashboard.html")
        html_content = template.render(result=result)

        filepath = os.path.join(self.output_dir, "docbench_report.html")
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(html_content)
        return filepath

    def generate(self, result: BenchmarkResult) -> tuple[str, str]:
        json_path = self.generate_json(result)
        html_path = self.generate_html(result)
        return json_path, html_path
