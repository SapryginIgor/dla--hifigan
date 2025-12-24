import shutil



file = open('LJSpeech-1.1/validation.txt', 'r')
# s = file.readlines()
# for line in s:
#     wav_name = line.split('|')[0]
#     wav_name += '.wav'
#     shutil.copyfile('LJSpeech-1.1/wavs/' + wav_name, 'test_files/' + wav_name)
sorted_files = sorted(file.readlines(), key=lambda x: x.split('|')[0])
with open('generated_files/validation.txt', 'w') as f:
    f.write('\n'.join(sorted_files) + '\n')

