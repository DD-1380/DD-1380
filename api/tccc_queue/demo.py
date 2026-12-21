"""Gradio page that reads a card by calling the queue."""

from __future__ import annotations

import json

from tccc_queue.client import QueueError, image_bytes, recognize


def build(base_url: str):
    """A front image and a back image. The button posts them to /jobs."""

    import gradio as gr

    def read_card(front_path: str | None, back_path: str | None):
        front = image_bytes(front_path)
        back = image_bytes(back_path)
        if front is None or back is None:
            return {"error": "upload the front and the back"}
        try:
            body = recognize(base_url, front, back)
        except QueueError as exc:
            return {"error": exc.message}
        return body

    with gr.Blocks(title="TCCC card") as demo:
        gr.Markdown("Read card uploads the two photos and waits for the card JSON.")
        with gr.Row():
            front = gr.Image(label="Front", type="filepath", sources=["upload"])
            back = gr.Image(label="Back", type="filepath", sources=["upload"])
        read = gr.Button("Read card")
        result = gr.JSON(label="Card")
        read.click(read_card, [front, back], result)
    return demo


def main(base_url: str) -> None:
    demo = build(base_url)
    demo.launch(share=True, prevent_thread_lock=True)
    print(json.dumps({"local": demo.local_url, "share": demo.share_url}), flush=True)
