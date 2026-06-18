import torch
from diffusers import CogVideoXPipeline
import imageio

class VideoGenerator:

    def __init__(self):

        self.pipe = CogVideoXPipeline.from_pretrained(
            "THUDM/CogVideoX-2b",
            torch_dtype=torch.float16
        )

        self.pipe.enable_model_cpu_offload()

    def generate(self, prompt, output_file):

        video = self.pipe(
            prompt=prompt,
            num_inference_steps=30,
            num_frames=49,
            guidance_scale=6
        ).frames[0]

        imageio.mimsave(
            output_file,
            video,
            fps=8
        )import sys

from PySide6.QtWidgets import QApplication

from ui import MainWindow

app = QApplication(sys.argv)

window = MainWindow()

window.show()

sys.exit(app.exec())
