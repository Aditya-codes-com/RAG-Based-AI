import os 
import subprocess

for file in os.listdir("videos"):
    # Split number and the rest
    parts = file.split(" - ", 1)   # split only at the first " - "
    tutorial_num = parts[0]

    # Remove extension from title
    file_name = os.path.splitext(parts[1])[0]  
    file_name = file_name.split("｜")[0]

    print(tutorial_num, "|", file_name)
    subprocess.run(["ffmpeg" ,"-i", f"videos/{file}" , f"audios/{tutorial_num}_{file_name}.mp3"])