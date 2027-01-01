param([string]$Out)
Add-Type -AssemblyName System.Speech
$d = Join-Path ([IO.Path]::GetTempPath()) ("dubber_" + [guid]::NewGuid().ToString('N')); New-Item -ItemType Directory $d | Out-Null
$say = @(
  @('Microsoft David Desktop','blue','Good morning, Mary. Did you find the old map in the kitchen?'),
  @('Microsoft Zira Desktop','darkred','Yes, I found it. But somebody has torn away the last page!'),
  @('Microsoft David Desktop','blue','That is terrible news. We must leave before the sun goes down.'),
  @('Microsoft Zira Desktop','darkred','Wait, be quiet. I can hear someone standing outside the door.'),
  @('Microsoft David Desktop','blue','Do not worry. It is only the neighbour and his little dog.'))
$list = @(); $i = 0
foreach ($l in $say) {
  $s = New-Object System.Speech.Synthesis.SpeechSynthesizer
  $s.SelectVoice($l[0]); $s.SetOutputToWaveFile("$d\$i.wav"); $s.Speak($l[2]); $s.Dispose()
  ffmpeg -v error -y -f lavfi -i "color=$($l[1]):s=640x360:r=25" -i "$d\$i.wav" -af "apad=pad_dur=0.5,aresample=44100" -ac 2 -shortest -c:v libx264 -pix_fmt yuv420p -c:a pcm_s16le "$d\$i.mkv"
  $list += "file '$i.mkv'"; $i++
}
Set-Content "$d\list.txt" $list
ffmpeg -v error -y -f concat -i "$d\list.txt" -f lavfi -i "aevalsrc='0.05*sin(2*PI*220*t)*(0.6+0.4*sin(2*PI*2*t))+0.04*sin(2*PI*330*t)':s=44100" -filter_complex "[0:a][1:a]amix=inputs=2:duration=first:normalize=0[a]" -map 0:v -map "[a]" -c:v copy -c:a aac $Out
Remove-Item -Recurse -Force $d
