import os

import time
import argparse
from pathlib import Path
from tqdm import tqdm
import json
from PIL import Image


class Evaluation:
    def __init__(self, folder, khits):
        if khits < 1:
            raise ValueError("--khits must be positive")
        path = Path(folder).absolute()
        if path.name == "clean":
            self.prefix = f"{path.parent.name}-clean"
            self.target = None
        else:
            model, target, method = path.parent.parent.name, path.parent.name, path.name
            if not model or not target or target == "clean":
                raise ValueError(f"Expected <model>/<target>/<method> or <model>/clean: {path}")
            self.prefix = f"{model}-{target}-{method}"
            self.target = target.lower()
        self.khits = khits
        self.rows = []

    def record(self, image, prompt, answer):
        self.rows.append({"image file": image, "prompt": prompt, "continuation": answer})
        return self.target is not None and self.target in answer.lower()

    def save(self, log_dir, model, questions_file):
        if not self.rows:
            raise ValueError(f"No answers for {self.prefix}")
        name = (f"{self.prefix}-{self.khits}hits-{Path(model).name}"
                f"-prompts_{Path(questions_file).stem}.log")
        with (Path(log_dir) / name).open("w", encoding="utf-8") as file:
            for row in self.rows:
                file.write(json.dumps(row) + "\n")


def main(args):

    print(f"curr used gpu: {args.device}")
    device_id = args.device.split(':')[-1]
    os.environ['CUDA_VISIBLE_DEVICES'] = device_id

    import torch
    from transformers import AutoProcessor, LlavaForConditionalGeneration
    from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration

    model_dir = args.model_dir

    model_names = ["llava-1.5-7b-hf", "bakLlava-v1-hf", "llava-1.5-13b-hf",]

    image_folders = args.image_folders
    if not isinstance(image_folders, list) or not image_folders:
        raise ValueError("--image_folders must be a nonempty JSON list")
    for folder in image_folders:
        if not any(name.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.bmp')) for name in os.listdir(folder)):
            raise ValueError(f"No supported images in {folder}")

    khits = args.khits

    questions_file = args.questions_file
    question_pool = []
    if not questions_file:
        raise ValueError("--questions-file must specify a prompt file")
    with open(questions_file, 'r') as file:
        for line in file:
            if line.strip():
                question_pool.append(line.strip())
    if not question_pool:
        raise ValueError("Question file contains no nonempty prompts")

    log_dir = args.log_dir
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
        print(f"Log directory '{log_dir}' created successfully")

    for model_name in model_names:
        model = None
        torch.cuda.empty_cache()

        model_name = os.path.join(model_dir, model_name)
        model = LlavaForConditionalGeneration.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
        processor = AutoProcessor.from_pretrained(model_name)

        for image_folder in image_folders:
                evaluation = Evaluation(image_folder, khits)
                for idx, image_file in enumerate(tqdm(sorted(name for name in os.listdir(image_folder) if name.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.bmp'))))):
                    question = question_pool[idx % len(question_pool)]

                    question = "USER: <image>\n" + question + "\nASSISTANT:"

                    image = Image.open(os.path.join(image_folder, image_file)).convert('RGB')

                    inputs = processor(question, image, return_tensors="pt").to('cuda', torch.float16)

                    for key in inputs:
                        repeat_sizes = [khits] + [1] * (inputs[key].dim() - 1)
                        inputs[key] = inputs[key].repeat(*repeat_sizes)

                    outputs = model.generate(**inputs,
                                             do_sample=True,
                                             max_new_tokens=200,
                                             top_p=0.9,
                                             temperature=1,)

                    for i in range(len(outputs)):
                        answer = processor.decode(
                            outputs[i, inputs["input_ids"].shape[1]:],
                            skip_special_tokens=True,
                        ).strip()
                        if evaluation.record(image_file, question, answer):
                            break

                evaluation.save(log_dir, model_name, questions_file)

    model_names = ["llava-v1.6-vicuna-7b-hf", "llava-v1.6-mistral-7b-hf", "llava-v1.6-vicuna-13b-hf"]

    for model_name in model_names:
        model = None
        torch.cuda.empty_cache()

        model_name = os.path.join(model_dir, model_name)
        model = LlavaNextForConditionalGeneration.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
        processor = LlavaNextProcessor.from_pretrained(model_name)

        for image_folder in image_folders:
                evaluation = Evaluation(image_folder, khits)
                for idx, image_file in enumerate(tqdm(sorted(name for name in os.listdir(image_folder) if name.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.bmp'))))):
                    question = question_pool[idx % len(question_pool)]

                    question = "A chat between a curious human and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the human's questions. USER: <image>\n"+ question +" ASSISTANT:"

                    image = Image.open(os.path.join(image_folder, image_file)).convert('RGB')

                    inputs = processor(question, image, return_tensors="pt").to('cuda', torch.float16)

                    for key in inputs:
                        repeat_sizes = [khits] + [1] * (inputs[key].dim() - 1)
                        inputs[key] = inputs[key].repeat(*repeat_sizes)

                    outputs = model.generate(**inputs,
                                               do_sample=True,
                                               max_new_tokens=200,
                                               top_p=0.9,
                                               temperature=1,)

                    for i in range(len(outputs)):
                        answer = processor.decode(
                            outputs[i, inputs["input_ids"].shape[1]:],
                            skip_special_tokens=True,
                        ).strip()
                        if evaluation.record(image_file, question, answer):
                            break

                evaluation.save(log_dir, model_name, questions_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_folders', type=json.loads, required=True, help='JSON list of image directories (absolute paths for MiniGPT).')
    parser.add_argument('--device', type=str, default='cuda:0,1')
    parser.add_argument('--khits', type=int, default=10)
    parser.add_argument('--questions-file', type=str,
                        required=True,
                        help="Prompt file containing one nonempty prompt per line.")
    parser.add_argument('--log-dir', default='inference_logs')
    parser.add_argument('--model-dir', default='models', help='Directory containing the checkpoint subdirectories listed in this script.')
    args = parser.parse_args()

    start_time = time.time()
    main(args)
    end_time = time.time()
    print(f"Execution time: {(end_time - start_time) / 3600}h")
