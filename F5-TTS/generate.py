from pydub import AudioSegment

audio = AudioSegment.from_mp3("ref_tamil.mp3")

# enforce correct format
audio = audio.set_frame_rate(22050).set_channels(1)

audio.export("ref_tamil.wav", format="wav")

print("Converted to ref_tamil.wav")