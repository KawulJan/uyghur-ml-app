import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image
import easyocr
from transformers import pipeline, AutoProcessor, VitsModel
import torch
import sounddevice as sd
import wavio
import os

# مودېللارنى يۈكلەش
ocr_reader = easyocr.Reader(['ug'])  # ئۇيغۇرچە OCR
asr_pipeline = pipeline("automatic-speech-recognition", model="ixxan/whisper-small-uyghur-thugy20")
tts_model = VitsModel.from_pretrained("facebook/mms-tts-uig-script_arabic")
tts_processor = AutoProcessor.from_pretrained("facebook/mms-tts-uig-script_arabic")


def recognize_image(image_path):
    img = Image.open(image_path)
    result = ocr_reader.readtext(image_path, detail=0)
    text = ' '.join(result)
    return text


def recognize_audio(audio_path=None):
    if audio_path is None:
        # ئاۋاز خاتىرىلەش
        fs = 16000
        duration = 5  # سېكۇنت
        recording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
        sd.wait()
        wavio.write("temp.wav", recording, fs, sampwidth=2)
        audio_path = "temp.wav"
    result = asr_pipeline(audio_path)
    return result['text']


def text_to_speech(text, output_path="output.wav"):
    inputs = tts_processor(text, return_tensors="pt")
    with torch.no_grad():
        waveform = tts_model(**inputs).waveform
    wavio.write(output_path, waveform.squeeze().cpu().numpy(), tts_processor.sampling_rate, sampwidth=2)
    os.system(f"start {output_path}")  # ئاۋاز ئويناش


def main():
    root = tk.Tk()
    root.title("ئۇيغۇرچە ML ھەرپ تونۇش سىستېمىسى")
    root.geometry("600x400")

    def process_input(input_type):
        if input_type == "image":
            file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.png *.jpg")])
            if file_path:
                text = recognize_image(file_path)
        elif input_type == "audio":
            text = recognize_audio()
        elif input_type == "text":
            text = text_entry.get()
        else:
            text = recognize_audio()  # خاتىرىلەش

        if text:
            text_area.delete(1.0, tk.END)
            text_area.insert(tk.END, text)
            text_to_speech(text)
        else:
            messagebox.showerror("خاتالىق", "تونۇلمىدى!")

    # GUI ئېلېمېنتلىرى
    tk.Button(root, text="رەسىم تاللاش", command=lambda: process_input("image")).pack(pady=5)
    tk.Button(root, text="ئاۋاز تاللاش", command=lambda: process_input("audio_file")).pack(pady=5)
    tk.Button(root, text="ئاۋاز خاتىرىلەش", command=lambda: process_input("record")).pack(pady=5)

    text_entry = tk.Entry(root, width=50)
    text_entry.pack(pady=5)
    tk.Button(root, text="تېكىست كىرگۈزۈش", command=lambda: process_input("text")).pack(pady=5)

    text_area = tk.Text(root, height=10, width=60)
    text_area.pack(pady=10)

    root.mainloop()


if __name__ == "__main__":
    main()