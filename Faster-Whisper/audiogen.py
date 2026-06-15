"""
Script 1 — Generate separate ~35s audio files for 12 languages
Languages: English, Hindi, Tamil, Telugu, Kannada, Malayalam,
           Bengali, French, German, Spanish, Korean, Japanese

Each file is saved as:  audio_samples/<lang_code>_<lang_name>.wav
Pure natural sentences — no mixing of languages.
"""

import os, sys, io

def pip(pkg):
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

print("📦 Installing dependencies...")
for p in ["gtts", "pydub", "numpy", "soundfile"]:
    pip(p)

from gtts import gTTS
from pydub import AudioSegment
import numpy as np
import soundfile as sf

OUTPUT_DIR  = "audio_samples"
TARGET_SEC  = 36          # target duration per file
SAMPLE_RATE = 16000
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Sentence banks per language (natural, everyday speech) ───────────────────
LANGUAGES = {

    "en": {
        "name": "English",
        "gtts_lang": "en",
        "sentences": [
            "The weather today is really pleasant, perfect for a morning walk in the park.",
            "I usually have a cup of coffee before starting my work in the morning.",
            "She called me yesterday to discuss the project deadline next Friday.",
            "The new restaurant downtown has amazing pasta and a great dessert menu.",
            "I forgot to bring my umbrella and got completely soaked in the rain.",
            "He has been working at the same company for more than fifteen years now.",
            "We are planning a road trip to the mountains this coming long weekend.",
            "The internet connection has been very slow since yesterday evening.",
            "Can you please send me the report before the end of the day today?",
            "They finally finished renovating their house after three long months of work.",
            "My daughter started learning piano last month and she is picking it up fast.",
            "The traffic on the highway was terrible during the morning rush hour today.",
        ],
    },

    "hi": {
        "name": "Hindi",
        "gtts_lang": "hi",
        "sentences": [
            "आज मौसम बहुत अच्छा है, सुबह की सैर के लिए एकदम सही है।",
            "मैं हर रोज़ काम शुरू करने से पहले एक कप चाय पीता हूँ।",
            "उसने कल मुझे फोन करके अगले शुक्रवार की डेडलाइन के बारे में बताया।",
            "शहर के बीच में जो नया रेस्तरां खुला है, वहाँ का खाना बहुत स्वादिष्ट है।",
            "मैं छाता लाना भूल गया और बारिश में पूरी तरह भीग गया।",
            "वो पिछले पंद्रह सालों से एक ही कंपनी में काम कर रहे हैं।",
            "हम इस लंबे वीकेंड पर पहाड़ों की तरफ रोड ट्रिप की योजना बना रहे हैं।",
            "कल शाम से इंटरनेट की स्पीड बहुत धीमी हो गई है।",
            "क्या आप मुझे आज दिन के अंत तक रिपोर्ट भेज सकते हैं?",
            "तीन महीने की कड़ी मेहनत के बाद आखिरकार उन्होंने अपना घर ठीक करवा लिया।",
            "मेरी बेटी ने पिछले महीने पियानो सीखना शुरू किया और वो बहुत तेज़ी से सीख रही है।",
            "आज सुबह हाईवे पर ट्रैफिक बहुत ज़्यादा था।",
        ],
    },

    "ta": {
        "name": "Tamil",
        "gtts_lang": "ta",
        "sentences": [
            "இன்று வானிலை மிகவும் அழகாக இருக்கிறது, காலை நடைப்பயிற்சிக்கு ஏற்றதாக உள்ளது.",
            "நான் தினமும் வேலை தொடங்குவதற்கு முன்பு ஒரு கப் காபி குடிப்பேன்.",
            "அவள் நேற்று என்னை அழைத்து அடுத்த வெள்ளிக்கிழமை டெட்லைன் பற்றி பேசினாள்.",
            "நகரின் மையத்தில் புதிதாக திறந்த உணவகத்தில் சாப்பாடு மிகவும் சுவையாக இருக்கிறது.",
            "குடை எடுத்து வர மறந்துவிட்டேன், மழையில் முழுவதும் நனைந்துவிட்டேன்.",
            "அவர் கடந்த பதினைந்து ஆண்டுகளாக அதே நிறுவனத்தில் பணிபுரிகிறார்.",
            "இந்த வரும் நீண்ட விடுமுறையில் மலைகளுக்கு சாலை பயணம் திட்டமிட்டுள்ளோம்.",
            "நேற்று மாலையிலிருந்து இணைய இணைப்பு மிகவும் மெதுவாக உள்ளது.",
            "இன்று நாள் முடிவதற்கு முன்பு என்னிடம் அறிக்கையை அனுப்ப முடியுமா?",
            "மூன்று மாதங்களுக்கும் மேலான கடுமையான வேலைக்குப் பிறகு அவர்கள் வீட்டை சீரமைத்தனர்.",
            "என் மகள் கடந்த மாதம் பியானோ கற்க ஆரம்பித்தாள், மிக விரைவாக கற்றுக்கொள்கிறாள்.",
            "இன்று காலை நெடுஞ்சாலையில் போக்குவரத்து நெரிசல் மிகவும் அதிகமாக இருந்தது.",
        ],
    },

    "te": {
        "name": "Telugu",
        "gtts_lang": "te",
        "sentences": [
            "ఈరోజు వాతావరణం చాలా బాగుంది, ఉదయం నడకకు అనువుగా ఉంది.",
            "నేను ప్రతిరోజూ పని ప్రారంభించే ముందు ఒక కప్పు కాఫీ తాగుతాను.",
            "ఆమె నిన్న నాకు ఫోన్ చేసి వచ్చే శుక్రవారం గడువు గురించి చెప్పింది.",
            "నగరం మధ్యలో కొత్తగా తెరిచిన రెస్టారెంట్‌లో తినుబండారాలు చాలా రుచిగా ఉన్నాయి.",
            "గొడుగు తీసుకురావడం మరిచిపోయాను, వర్షంలో పూర్తిగా తడిసిపోయాను.",
            "అతను గత పదిహేను సంవత్సరాలుగా అదే కంపెనీలో పని చేస్తున్నాడు.",
            "మేము ఈ రాబోయే సుదీర్ఘ వారాంతంలో పర్వతాలకు రోడ్ ట్రిప్ ప్లాన్ చేస్తున్నాం.",
            "నిన్న సాయంత్రం నుండి ఇంటర్నెట్ కనెక్షన్ చాలా నెమ్మదిగా ఉంది.",
            "మీరు నాకు ఈరోజు చివరిలోపు నివేదికను పంపగలరా?",
            "మూడు నెలల కష్టపడిన పని తర్వాత చివరకు వారు తమ ఇంటిని పునరుద్ధరించారు.",
            "నా కుమార్తె గత నెల పియానో నేర్చుకోవడం ప్రారంభించింది మరియు చాలా వేగంగా నేర్చుకుంటోంది.",
            "ఈరోజు ఉదయం హైవేపై ట్రాఫిక్ చాలా ఎక్కువగా ఉంది.",
        ],
    },

    "kn": {
        "name": "Kannada",
        "gtts_lang": "kn",
        "sentences": [
            "ಇಂದು ಹವಾಮಾನ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ, ಬೆಳಿಗ್ಗೆ ವಾಕಿಂಗ್‌ಗೆ ಅನುಕೂಲವಾಗಿದೆ.",
            "ನಾನು ಪ್ರತಿದಿನ ಕೆಲಸ ಶುರು ಮಾಡುವ ಮೊದಲು ಒಂದು ಕಪ್ ಕಾಫಿ ಕುಡಿಯುತ್ತೇನೆ.",
            "ಅವಳು ನಿನ್ನೆ ನನಗೆ ಫೋನ್ ಮಾಡಿ ಮುಂದಿನ ಶುಕ್ರವಾರದ ಗಡುವಿನ ಬಗ್ಗೆ ಮಾತನಾಡಿದಳು.",
            "ನಗರದ ಕೇಂದ್ರದಲ್ಲಿ ಹೊಸದಾಗಿ ತೆರೆದ ರೆಸ್ಟೋರೆಂಟ್‌ನಲ್ಲಿ ಊಟ ತುಂಬಾ ರುಚಿಯಾಗಿದೆ.",
            "ಛತ್ರಿ ತೆಗೆದುಕೊಂಡು ಬರಲು ಮರೆತೆ, ಮಳೆಯಲ್ಲಿ ಸಂಪೂರ್ಣ ನೆನೆದೆ.",
            "ಅವರು ಕಳೆದ ಹದಿನೈದು ವರ್ಷಗಳಿಂದ ಅದೇ ಕಂಪನಿಯಲ್ಲಿ ಕೆಲಸ ಮಾಡುತ್ತಿದ್ದಾರೆ.",
            "ನಾವು ಈ ಬರುವ ದೀರ್ಘ ವಾರಾಂತ್ಯದಲ್ಲಿ ಪರ್ವತಗಳಿಗೆ ರೋಡ್ ಟ್ರಿಪ್ ಯೋಜಿಸಿದ್ದೇವೆ.",
            "ನಿನ್ನೆ ಸಂಜೆಯಿಂದ ಇಂಟರ್ನೆಟ್ ಸಂಪರ್ಕ ತುಂಬಾ ನಿಧಾನವಾಗಿದೆ.",
            "ನೀವು ನನಗೆ ಇಂದು ದಿನ ಮುಗಿಯುವ ಮೊದಲು ವರದಿ ಕಳುಹಿಸಬಹುದೇ?",
            "ಮೂರು ತಿಂಗಳ ಕಠಿಣ ಪರಿಶ್ರಮದ ನಂತರ ಅವರು ಕೊನೆಗೆ ತಮ್ಮ ಮನೆಯನ್ನು ನವೀಕರಿಸಿದರು.",
            "ನನ್ನ ಮಗಳು ಕಳೆದ ತಿಂಗಳು ಪಿಯಾನೋ ಕಲಿಯಲು ಪ್ರಾರಂಭಿಸಿದಳು ಮತ್ತು ತ್ವರಿತವಾಗಿ ಕಲಿಯುತ್ತಿದ್ದಾಳೆ.",
            "ಇಂದು ಬೆಳಿಗ್ಗೆ ಹೆದ್ದಾರಿಯಲ್ಲಿ ಸಂಚಾರ ದಟ್ಟಣೆ ತುಂಬಾ ಹೆಚ್ಚಾಗಿತ್ತು.",
        ],
    },

    "ml": {
        "name": "Malayalam",
        "gtts_lang": "ml",
        "sentences": [
            "ഇന്ന് കാലാവസ്ഥ വളരെ നല്ലതാണ്, രാവിലെ നടക്കാൻ അനുയോജ്യമാണ്.",
            "ഞാൻ എല്ലാ ദിവസവും ജോലി തുടങ്ങുന്നതിന് മുൻപ് ഒരു കപ്പ് കാപ്പി കുടിക്കും.",
            "അവൾ ഇന്നലെ എന്നെ വിളിച്ച് അടുത്ത വെള്ളിയാഴ്ചത്തെ സമയ പരിധിയെ കുറിച്ച് സംസാരിച്ചു.",
            "നഗരത്തിന്റെ മധ്യഭാഗത്ത് പുതുതായി തുറന്ന റെസ്റ്റോറന്റിലെ ഭക്ഷണം വളരെ രുചിയാണ്.",
            "കുട എടുക്കാൻ മറന്നു, മഴയിൽ പൂർണ്ണമായും നനഞ്ഞു.",
            "അദ്ദേഹം കഴിഞ്ഞ പതിനഞ്ച് വർഷമായി ഒരേ കമ്പനിയിൽ ജോലി ചെയ്യുന്നു.",
            "ഈ വരുന്ന ദീർഘ അവധിക്കാലത്ത് ഞങ്ങൾ മലകളിലേക്ക് ഒരു റോഡ് ട്രിപ്പ് ആസൂത്രണം ചെയ്തിട്ടുണ്ട്.",
            "ഇന്നലെ വൈകുന്നേരം മുതൽ ഇന്റർനെറ്റ് കണക്ഷൻ വളരെ മന്ദഗതിയിലാണ്.",
            "ഇന്ന് ദിവസം അവസാനിക്കുന്നതിന് മുൻപ് എനിക്ക് റിപ്പോർട്ട് അയക്കാൻ പറ്റുമോ?",
            "മൂന്ന് മാസത്തെ കഠിനമായ പ്രയത്നത്തിന് ശേഷം ഒടുവിൽ അവർ വീട് നവീകരിച്ചു.",
            "എന്റെ മകൾ കഴിഞ്ഞ മാസം പിയാനോ പഠിക്കാൻ തുടങ്ങി, വളരെ വേഗം പഠിക്കുന്നു.",
            "ഇന്ന് രാവിലെ ഹൈവേയിൽ ഗതാഗതക്കുരുക്ക് വളരെ കൂടുതലായിരുന്നു.",
        ],
    },

    "bn": {
        "name": "Bengali",
        "gtts_lang": "bn",
        "sentences": [
            "আজকের আবহাওয়া খুব সুন্দর, সকালে হাঁটার জন্য একদম উপযুক্ত।",
            "আমি প্রতিদিন কাজ শুরু করার আগে এক কাপ চা খাই।",
            "সে গতকাল আমাকে ফোন করে আগামী শুক্রবারের ডেডলাইন নিয়ে কথা বলল।",
            "শহরের কেন্দ্রে নতুন খোলা রেস্তোরাঁয় খাবার খুব সুস্বাদু।",
            "ছাতা নিয়ে আসতে ভুলে গিয়েছিলাম, বৃষ্টিতে সম্পূর্ণ ভিজে গেলাম।",
            "তিনি গত পনেরো বছর ধরে একই কোম্পানিতে কাজ করছেন।",
            "আমরা এই আসছে লম্বা সপ্তাহান্তে পাহাড়ে রোড ট্রিপের পরিকল্পনা করছি।",
            "গতকাল সন্ধ্যা থেকে ইন্টারনেট সংযোগ খুব ধীর হয়ে গেছে।",
            "আপনি কি আজকের মধ্যে আমাকে রিপোর্টটা পাঠাতে পারবেন?",
            "তিন মাসের কঠোর পরিশ্রমের পর অবশেষে তারা বাড়িটা সংস্কার করে নিল।",
            "আমার মেয়ে গত মাস থেকে পিয়ানো শিখছে এবং খুব দ্রুত শিখছে।",
            "আজ সকালে হাইওয়েতে যানজট খুব বেশি ছিল।",
        ],
    },

    "fr": {
        "name": "French",
        "gtts_lang": "fr",
        "sentences": [
            "Le temps est vraiment agréable aujourd'hui, parfait pour une promenade matinale.",
            "Je bois toujours une tasse de café avant de commencer à travailler le matin.",
            "Elle m'a appelé hier pour discuter de la date limite du projet vendredi prochain.",
            "Le nouveau restaurant au centre-ville propose des pâtes excellentes et un beau menu de desserts.",
            "J'ai oublié d'apporter mon parapluie et je me suis fait complètement tremper par la pluie.",
            "Il travaille dans la même entreprise depuis plus de quinze ans maintenant.",
            "Nous planifions un road trip à la montagne ce prochain long week-end.",
            "La connexion internet est très lente depuis hier soir.",
            "Pourriez-vous m'envoyer le rapport avant la fin de la journée aujourd'hui?",
            "Ils ont enfin fini de rénover leur maison après trois longs mois de travaux.",
            "Ma fille a commencé à apprendre le piano le mois dernier et elle progresse très vite.",
            "La circulation sur l'autoroute était terrible ce matin pendant les heures de pointe.",
        ],
    },

    "de": {
        "name": "German",
        "gtts_lang": "de",
        "sentences": [
            "Das Wetter ist heute wirklich angenehm, perfekt für einen Morgenspaziergang im Park.",
            "Ich trinke jeden Morgen eine Tasse Kaffee, bevor ich mit der Arbeit beginne.",
            "Sie hat mich gestern angerufen, um über die Projektfrist nächsten Freitag zu sprechen.",
            "Das neue Restaurant in der Innenstadt hat tolle Pasta und eine großartige Dessertkarte.",
            "Ich habe vergessen, meinen Regenschirm mitzunehmen, und bin völlig nass geworden.",
            "Er arbeitet seit mehr als fünfzehn Jahren in derselben Firma.",
            "Wir planen einen Roadtrip in die Berge an diesem langen Wochenende.",
            "Die Internetverbindung ist seit gestern Abend sehr langsam.",
            "Könnten Sie mir den Bericht bitte bis zum Ende des heutigen Tages schicken?",
            "Sie haben ihr Haus nach drei langen Monaten der Renovierung endlich fertiggestellt.",
            "Meine Tochter hat letzten Monat angefangen Klavier zu lernen und macht sehr schnelle Fortschritte.",
            "Der Verkehr auf der Autobahn war heute Morgen während der Hauptverkehrszeit schrecklich.",
        ],
    },

    "es": {
        "name": "Spanish",
        "gtts_lang": "es",
        "sentences": [
            "El clima de hoy es muy agradable, perfecto para dar un paseo por la mañana.",
            "Siempre tomo una taza de café antes de empezar a trabajar por la mañana.",
            "Ella me llamó ayer para hablar sobre la fecha límite del proyecto el próximo viernes.",
            "El nuevo restaurante del centro de la ciudad tiene una pasta increíble y un gran menú de postres.",
            "Olvidé traer mi paraguas y me empapé completamente con la lluvia.",
            "Él ha estado trabajando en la misma empresa durante más de quince años.",
            "Estamos planeando un viaje por carretera a las montañas este largo fin de semana.",
            "La conexión a internet ha estado muy lenta desde ayer por la noche.",
            "¿Podría enviarme el informe antes del final del día de hoy?",
            "Finalmente terminaron de renovar su casa después de tres largos meses de trabajo.",
            "Mi hija comenzó a aprender piano el mes pasado y lo está aprendiendo muy rápido.",
            "El tráfico en la autopista esta mañana durante la hora punta fue terrible.",
        ],
    },

    "ko": {
        "name": "Korean",
        "gtts_lang": "ko",
        "sentences": [
            "오늘 날씨가 정말 좋아서 아침 산책하기에 딱 좋아요.",
            "저는 매일 아침 일을 시작하기 전에 커피 한 잔을 마셔요.",
            "그녀는 어제 저한테 전화해서 다음 주 금요일 마감일에 대해 이야기했어요.",
            "시내에 새로 생긴 레스토랑은 파스타가 정말 맛있고 디저트 메뉴도 훌륭해요.",
            "우산을 깜빡 잊고 나왔다가 비를 흠뻑 맞았어요.",
            "그는 15년 넘게 같은 회사에서 일하고 있어요.",
            "이번 긴 주말에 산으로 드라이브 여행을 계획하고 있어요.",
            "어제 저녁부터 인터넷 연결이 너무 느려졌어요.",
            "오늘 업무 시간이 끝나기 전에 보고서를 보내주실 수 있을까요?",
            "세 달 동안의 긴 공사 끝에 드디어 집 리모델링을 마쳤어요.",
            "딸이 지난달에 피아노를 배우기 시작했는데 정말 빠르게 배우고 있어요.",
            "오늘 아침 출근 시간대에 고속도로 교통 체증이 너무 심했어요.",
        ],
    },

    "ja": {
        "name": "Japanese",
        "gtts_lang": "ja",
        "sentences": [
            "今日は本当に気持ちのいい天気で、朝のお散歩にぴったりです。",
            "毎朝、仕事を始める前にコーヒーを一杯飲みます。",
            "彼女は昨日私に電話してきて、来週の金曜日の締め切りについて話しました。",
            "繁華街の新しいレストランはパスタが最高で、デザートのメニューも素晴らしいです。",
            "傘を持ってくるのを忘れて、雨でびしょびしょになってしまいました。",
            "彼は十五年以上も同じ会社で働き続けています。",
            "今度の長い週末に山へのドライブ旅行を計画しています。",
            "昨日の夕方からインターネットの接続がとても遅くなっています。",
            "今日の終業時刻までにレポートを送っていただけますか？",
            "三ヶ月間の長い工事の末、ようやく家のリノベーションが完了しました。",
            "娘は先月ピアノを習い始めて、とても早く上達しています。",
            "今朝は通勤ラッシュの時間帯に高速道路の渋滞がひどかったです。",
        ],
    },
}

# ── Generate audio for each language ─────────────────────────────────────────
def build_audio(lang_code: str, lang_info: dict) -> str:
    from pydub import AudioSegment
    name      = lang_info["name"]
    gtts_lang = lang_info["gtts_lang"]
    sentences = lang_info["sentences"]

    print(f"\n[{lang_code.upper()}] {name} — generating audio...")
    combined = AudioSegment.empty()
    silence  = AudioSegment.silent(duration=600)   # 600ms pause between sentences

    for i, sent in enumerate(sentences):
        try:
            buf = io.BytesIO()
            gTTS(text=sent, lang=gtts_lang, slow=False).write_to_fp(buf)
            buf.seek(0)
            seg = AudioSegment.from_file(buf, format="mp3")
            combined += seg + silence
            print(f"   Sentence {i+1:>2}/{len(sentences)}  "
                  f"(total: {len(combined)/1000:.1f}s)", end="\r")
            if len(combined) / 1000 >= TARGET_SEC:
                break
        except Exception as e:
            print(f"\n   ⚠️  Sentence {i+1} failed: {e}")

    # pad if still short
    while len(combined) / 1000 < TARGET_SEC:
        combined += combined
    combined = combined[: TARGET_SEC * 1000]
    combined = combined.set_frame_rate(SAMPLE_RATE).set_channels(1).set_sample_width(2)

    fname = os.path.join(OUTPUT_DIR, f"{lang_code}_{name.lower()}.wav")
    combined.export(fname, format="wav")
    dur = len(combined) / 1000
    kb  = os.path.getsize(fname) / 1024
    print(f"\n   ✅  Saved: {fname}  ({dur:.1f}s, {kb:.0f} KB)")
    return fname

# ── MAIN ──────────────────────────────────────────────────────────────────────
import io   # needed inside build_audio

if __name__ == "__main__":
    print("=" * 60)
    print("  MULTILINGUAL AUDIO GENERATOR")
    print(f"  {len(LANGUAGES)} languages × ~{TARGET_SEC}s each")
    print("=" * 60)

    generated = []
    failed    = []

    for code, info in LANGUAGES.items():
        try:
            path = build_audio(code, info)
            generated.append((code, info["name"], path))
        except Exception as e:
            print(f"\n❌ [{code}] {info['name']} failed: {e}")
            failed.append((code, info["name"]))

    print("\n" + "=" * 60)
    print(f"  ✅ Generated : {len(generated)} / {len(LANGUAGES)} files")
    print(f"  📁 Directory : {os.path.abspath(OUTPUT_DIR)}/")
    print("=" * 60)
    for code, name, path in generated:
        kb = os.path.getsize(path) / 1024
        print(f"   {code:<4}  {name:<12}  {os.path.basename(path)}  ({kb:.0f} KB)")
    if failed:
        print("\n  ❌ Failed:")
        for code, name in failed:
            print(f"   {code}  {name}")

    print("\n▶  Run script2_faster_whisper_benchmark.py next.")