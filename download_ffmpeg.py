import os
import urllib.request
import zipfile
import shutil

def download_file(url, dest):
    print(f"Downloading {url} to {dest}...")
    headers = {'User-Agent': 'Mozilla/5.0'}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req) as response, open(dest, 'wb') as out_file:
        shutil.copyfileobj(response, out_file)
    print("Download complete.")

def main():
    bin_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'bin'))
    os.makedirs(bin_dir, exist_ok=True)
    
    # FFmpeg 6.1 win-64 prebuilt from ffbinaries
    ffmpeg_url = "https://github.com/ffbinaries/ffbinaries-prebuilt/releases/download/v6.1/ffmpeg-6.1-win-64.zip"
    ffprobe_url = "https://github.com/ffbinaries/ffbinaries-prebuilt/releases/download/v6.1/ffprobe-6.1-win-64.zip"
    
    ffmpeg_zip = os.path.join(bin_dir, "ffmpeg.zip")
    ffprobe_zip = os.path.join(bin_dir, "ffprobe.zip")
    
    try:
        download_file(ffmpeg_url, ffmpeg_zip)
        print("Extracting ffmpeg...")
        with zipfile.ZipFile(ffmpeg_zip, 'r') as zip_ref:
            zip_ref.extractall(bin_dir)
        os.remove(ffmpeg_zip)
        
        download_file(ffprobe_url, ffprobe_zip)
        print("Extracting ffprobe...")
        with zipfile.ZipFile(ffprobe_zip, 'r') as zip_ref:
            zip_ref.extractall(bin_dir)
        os.remove(ffprobe_zip)
        
        print(f"FFmpeg and FFprobe successfully installed in {bin_dir}")
        print(f"ffmpeg path: {os.path.join(bin_dir, 'ffmpeg.exe')}")
        print(f"ffprobe path: {os.path.join(bin_dir, 'ffprobe.exe')}")
    except Exception as e:
        print(f"Error downloading/extracting FFmpeg: {e}")

if __name__ == "__main__":
    main()
