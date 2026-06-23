import os, sys

base = os.path.dirname(os.path.abspath(__file__))

# Convert model binary
print("Converting model...", flush=True)
data = open(os.path.join(base, 'stories260K.bin'), 'rb').read()
print(f"Model size: {len(data)} bytes", flush=True)
with open(os.path.join(base, 'model_data.h'), 'w') as f:
    f.write('// Auto-generated model data\n')
    f.write('#ifndef MODEL_DATA_H\n#define MODEL_DATA_H\n\n')
    f.write('#include <stdint.h>\n\n')
    f.write('__attribute__((section(".model_rodata")))\n')
    f.write('const unsigned char model_data[] = {\n')
    for i in range(0, len(data), 16):
        chunk = data[i:i+16]
        line = ', '.join('0x%02x' % b for b in chunk)
        if i + 16 < len(data):
            f.write('  %s,\n' % line)
        else:
            f.write('  %s\n' % line)
    f.write('};\n')
    f.write('const unsigned int model_data_len = %d;\n\n#endif\n' % len(data))
print("model_data.h done", flush=True)

# Convert tokenizer binary
print("Converting tokenizer...", flush=True)
data = open(os.path.join(base, 'tok512.bin'), 'rb').read()
print(f"Tokenizer size: {len(data)} bytes", flush=True)
with open(os.path.join(base, 'tokenizer_data.h'), 'w') as f:
    f.write('// Auto-generated tokenizer data\n')
    f.write('#ifndef TOKENIZER_DATA_H\n#define TOKENIZER_DATA_H\n\n')
    f.write('#include <stdint.h>\n\n')
    f.write('const unsigned char tokenizer_data[] = {\n')
    for i in range(0, len(data), 16):
        chunk = data[i:i+16]
        line = ', '.join('0x%02x' % b for b in chunk)
        if i + 16 < len(data):
            f.write('  %s,\n' % line)
        else:
            f.write('  %s\n' % line)
    f.write('};\n')
    f.write('const unsigned int tokenizer_data_len = %d;\n\n#endif\n' % len(data))
print("tokenizer_data.h done", flush=True)
print("All done!", flush=True)
