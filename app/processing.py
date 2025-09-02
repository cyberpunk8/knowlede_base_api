import os
import time
import pypdf
from PIL import Image
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
import torch

def get_image_description(file_path: str, image_model, image_processor, device):
    if not image_model or not image_processor:
        return "Vision model not available."
    try:
        image = Image.open(file_path).convert("RGB")
        prompt = "<MORE_DETAILED_CAPTION>"
        inputs = image_processor(text=prompt, images=image, return_tensors="pt").to(device)
        
        generated_ids = image_model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"].to(torch.bfloat16),
            max_new_tokens=1024,
            num_beams=3
        )
        
        generated_text = image_processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        parsed_answer = image_processor.post_process_generation(generated_text, task=prompt, image_size=(image.width, image.height))
        
        return parsed_answer.get(prompt, "Could not generate caption.")
    except Exception as e:
        return f"Could not process image: {e}"

def extract_text_from_pdf(file_path: str):
    try:
        reader = pypdf.PdfReader(file_path)
        return "".join(page.extract_text() for page in reader.pages if page.extract_text())
    except Exception as e: return f"Could not read PDF: {e}"

class Preprocessor:
    def __init__(self, image_model, image_processor, device, folders):
        self.image_model = image_model
        self.image_processor = image_processor
        self.device = device
        self.folders = folders
        self.driver = None

    def _setup_driver(self):
        if not self.driver:
            opts = Options()
            opts.add_argument('--headless'); opts.add_argument('--no-sandbox'); opts.add_argument('--disable-dev-shm-usage')
            self.driver = webdriver.Chrome(options=opts)

    def _scrape_url_content(self, url):
        try:
            self.driver.get(url); time.sleep(2)
            soup = BeautifulSoup(self.driver.page_source, 'html.parser')
            return "\n".join([p.get_text(strip=True) for p in soup.find_all('p')])
        except Exception as e: return f"Failed to scrape {url}: {e}"

    def process_inputs(self):
        self._setup_driver()
        for folder, processor in [
            (self.folders["urls"], self.process_url_file),
            (self.folders["images"], self.process_image_file),
            (self.folders["pdfs"], self.process_pdf_file)
        ]:
            for filename in os.listdir(folder):
                processor(os.path.join(folder, filename))
        if self.driver: self.driver.quit(); self.driver = None
        return {"status": "Preprocessing complete"}

    def process_url_file(self, path):
        with open(path, 'r') as f: urls = [line.strip() for line in f if line.strip()]
        content = "\n\n".join([self._scrape_url_content(url) for url in urls])
        self._save_and_remove(path, content)

    def process_image_file(self, path):
        if self.image_model:
            content = get_image_description(path, self.image_model, self.image_processor, self.device)
            self._save_and_remove(path, content)
        else:
            os.remove(path)

    def process_pdf_file(self, path):
        content = extract_text_from_pdf(path)
        self._save_and_remove(path, content)

    def _save_and_remove(self, path, content):
        filename = os.path.basename(path)
        output_path = os.path.join(self.folders["processed"], f"{filename}.txt")
        with open(output_path, 'w', encoding='utf-8') as f: f.write(content)
        os.remove(path)
