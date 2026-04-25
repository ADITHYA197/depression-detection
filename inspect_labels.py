from pathlib import Path

root = Path('dataset')
train_paths = [p for p in root.rglob('*.wav') if 'dataset\\train' not in str(p).lower() and 'dataset\\test' not in str(p).lower()]
counts = {'Depressed': 0, 'Not Depressed': 0, 'Other': 0}
for p in train_paths:
    lower = str(p).lower()
    if 'depressed' in lower and 'non' not in lower:
        counts['Depressed'] += 1
    elif any(x in lower for x in ['non-depressed', 'non_depressed', 'nondepressed', 'not_depressed', 'not-depressed']):
        counts['Not Depressed'] += 1
    else:
        counts['Other'] += 1

print('Original source train file counts:')
print(counts)
print('\nSample original train directories:')
for p in sorted(root.rglob('Train_set'))[:10]:
    print('  ' + str(p))
