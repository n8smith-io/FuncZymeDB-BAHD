import json
import os

# load fasta sequences
def load_fasta(fasta_file):
    seqs = {}
    curr_id = None
    curr_seq = []
    
    with open(fasta_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                if curr_id:
                    seqs[curr_id] = ''.join(curr_seq)
                # extract protein id
                header = line[1:]
                parts = header.split('_')
                if len(parts) >= 3:
                    prot_id = '_'.join(parts[:2]) + '_' + parts[-1]
                else:
                    prot_id = header
                curr_id = prot_id
                curr_seq = []
            else:
                curr_seq.append(line)
        
        if curr_id:
            seqs[curr_id] = ''.join(curr_seq)
    
    return seqs

# main processing
json_file = '/local/storage/nate/1_FuncPred/BAHDv5_data_structure/OG/BAHDv6_orthology_db.json'
fasta_file = '/local/storage/nate/1_FuncPred/BAHDv5_data_structure/BLAST_DB_all_BAHD/all_BAHD.fasta'
output_dir = '/local/storage/nate/1_FuncPred/BAHDv5_data_structure/og_sequences'

# create output folder
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
    print(f'created output directory: {output_dir}')
else:
    print(f'using existing directory: {output_dir}')

print('loading fasta sequences...')
fasta_seqs = load_fasta(fasta_file)
print(f'loaded {len(fasta_seqs)} sequences')

print('loading json database...')
with open(json_file, 'r') as f:
    db = json.load(f)

orthogroups = db['orthogroups']
print(f'found {len(orthogroups)} orthogroups')

# process
print('processing orthogroups...')
output_count = 0
missing_count = 0
max_seqs_per_file = 1000

# track
file_num = 1
seqs_in_file = 0
curr_file = None

for og_id, og_data in orthogroups.items():
    
    unchar_enzs = og_data.get('unchar_enz', [])
    
    for enz_id in unchar_enzs:
        
        if enz_id in fasta_seqs:
            
            if curr_file is None or seqs_in_file >= max_seqs_per_file:
                if curr_file:
                    curr_file.close()
                out_path = os.path.join(output_dir, f'batch_{file_num}.fasta')
                curr_file = open(out_path, 'w')
                print(f'writing {out_path}')
                file_num += 1
                seqs_in_file = 0
            
            curr_file.write(f'>{og_id}_{enz_id}\n')
            curr_file.write(fasta_seqs[enz_id] + '\n')
            output_count += 1
            seqs_in_file += 1
        else:
            missing_count += 1

if curr_file:
    curr_file.close()

print(f'wrote {output_count} sequences across {file_num - 1} files')
print(f'{missing_count} enzyme ids not found in fasta')

