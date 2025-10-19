import streamlit as st
import easyocr
from transformers import pipeline, AutoProcessor, VitsModel
import torch
import wavio
import os
from streamlit_mic_recorder import mic_recorder

# مودېللارنى يۈكلەش
@st.cache_resource
def load_models():
    ocr_reader = easyocr.Reader(['ug'])  # ئۇيغۇرچە OCR
    asr_pipeline = pipeline("automatic-speech-recognition", model="ixxan/whisper-small-uyghur-thugy20")
    tts_model = VitsModel.from_pretrained("facebook/mms-tts-uig-script_arabic")
    tts_processor = AutoProcessor.from_pretrained("facebook/mms-tts-uig-script_arabic")
    return ocr_reader, asr_pipeline, tts_model, tts_processor

ocr_reader, asr_pipeline, tts_model, tts_processor = load_models()

def recognize_image(image):
    result = ocr_reader.readtext(image, detail=0)
    text = ' '.join(result)
    return text

def recognize_audio(audio_path):
    result = asr_pipeline(audio_path)
    return result['text']

def text_to_speech(text, output_path="output.wav"):
    inputs = tts_processor(text, return_tensors="pt")
    with torch.no_grad():
        waveform = tts_model(**inputs).waveform
    wavio.write(output_path, waveform.squeeze().cpu().numpy(), tts_processor.sampling_rate, sampwidth=2)
    return output_path

# ئەپ ئارايۈزى
st.title("ئۇيغۇرچە ML ھەرپ تونۇش تور ئەپى")

tab1, tab2, tab3, tab4 = st.tabs(["رەسىم تونۇش", "ئاۋاز تاللاش", "ئاۋاز خاتىرىلەش", "تېكىست كىرگۈزۈش"])

with tab1:
    uploaded_image = st.file_uploader("رەسىم تاللاڭ (PNG/JPG)", type=["png", "jpg", "jpeg"])
    if uploaded_image:
        text = recognize_image(uploaded_image.getvalue())
        st.write("تونۇلغان تېكىست:", text)
        audio_path = text_to_speech(text)
        st.audio(audio_path)

with tab2:
    uploaded_audio = st.file_uploader("ئاۋاز تاللاڭ (WAV/MP3)", type=["wav", "mp3"])
    if uploaded_audio:
        with open("temp_audio.wav", "wb") as f:
            f.write(uploaded_audio.getvalue())
        text = recognize_audio("temp_audio.wav")
        st.write("تونۇلغان تېكىست:", text)
        audio_path = text_to_speech(text)
        st.audio(audio_path)

with tab3:
    audio = mic_recorder(start_prompt="خاتىرىلەڭ", stop_prompt="توختىتىڭ", key='recorder')
    if audio:
        wavio.write("temp_recorded.wav", audio['bytes'], audio['sample_rate'], sampwidth=2)
        text = recognize_audio("temp_recorded.wav")
        st.write("تونۇلغان تېكىست:", text)
        audio_path = text_to_speech(text)
        st.audio(audio_path)

with tab4:
    text_input = st.text_input("تېكىست كىرگۈزۈڭ")
    if text_input:
        st.write("كىرگۈزۈلگەن تېكىست:", text_input)
        audio_path = text_to_speech(text_input)
        st.audio(audio_path)

# تەمىنات ئۈچۈن
if os.path.exists("temp_audio.wav"):
    os.remove("temp_audio.wav")
if os.path.exists("temp_recorded.wav"):
    os.remove("temp_recorded.wav")