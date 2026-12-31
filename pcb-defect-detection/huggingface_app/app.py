import gradio as gr
import torch
import spaces

old_load = torch.load
def unbricked_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return old_load(*args, **kwargs)
torch.load = unbricked_load

from ultralytics import YOLO

model = YOLO("best.pt")

@spaces.GPU
def predict_pcb(image):
    results = model.predict(image, conf=0.25, verbose=False)
    res_plotted = results[0].plot()
    return res_plotted[..., ::-1]

demo = gr.Interface(
    fn=predict_pcb,
    inputs=gr.Image(type="pil", label="Upload a photo of a circuit board"),
    outputs=gr.Image(type="numpy", label="Detected defects"),
    title="PCB Defect Detection",
    description="Upload a photo of a printed circuit board to find six types of defects."
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
