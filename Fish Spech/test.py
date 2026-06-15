import time
import os
from fish_audio_sdk import Session, TTSRequest


session = Session("ec63a173d7f048c59a6326244556fc7a")

test_cases = {
    "English": "Testing the throughput and latency of the Fish Speech model.",
    "Hindi": "फिश स्पीच मॉडल के थ्रूपुट और लेटेंसी का परीक्षण।",
    "Tamil": "பிஷ் ஸ்பீச் மாடலின் செயல்திறன் சோதனை.",
    "Telugu": "ఫిஷ் స్పీచ్ మోడల్ పనితీరు పరీక్ష.",
    "Kannada": "ಫಿಶ್ ಸ್ಪೀಚ್ ಮಾಡೆಲ್ ಕಾರ್ಯಕ್ಷಮತೆಯ ಪರೀಕ್ಷೆ.",
    "Malayalam": "ഫിഷ് സ്പീച്ച് മോഡലിന്റെ പ്രകടന പരിശോധന.",
    "Bengali": "ফিশ স্পিচ মডেলের পারফরম্যান্স পরীক্ষা।",
    "French": "Test de performance du modèle Fish Speech.",
    "German": "Leistungstest des Fish Speech-Modells.",
    "Spanish": "Prueba de rendimiento del modelo Fish Speech.",
    "Korean": "피시 스피치 모델의 성능 테스트.",
    "Japanese": "Fish Speech モデルのパフォーマンス テスト。"
}

def benchmark():
    os.makedirs("results", exist_ok=True)
    print(f"{'Language':<12} | {'Time (s)':<10} | {'Status'}")
    print("-" * 40)

    for lang, text in test_cases.items():
        start_time = time.perf_counter()
        
        try:
            # Generate audio using the S2-Pro model
            audio_content = b""
            for chunk in session.tts(TTSRequest(text=text)):
                audio_content += chunk
            
            elapsed = time.perf_counter() - start_time
            
            # Save the file
            with open(f"results/{lang}.mp3", "wb") as f:
                f.write(audio_content)
                
            print(f"{lang:<12} | {elapsed:.3f}s     | Success")
            
        except Exception as e:
            print(f"{lang:<12} | Error: {e}")

if __name__ == "__main__":
    benchmark()