mkdir -p OG_EMBOSS_consambig && \
singularity exec -B "$PWD":/data --pwd /data /programs/EMBOSS/emboss.sif bash -lc '
  set -e
  shopt -s nullglob
  for msa in OG_MSAs/*.aln.fa; do
    base=$(basename "$msa" .aln.fa)
    echo "→ consambig on $msa → OG_EMBOSS_consambig/${base}.consambig.fa"
    consambig -auto \
      -sequence "$msa" \
      -outseq  "OG_EMBOSS_consambig/${base}.consambig.fa" \
      -name    "$base"
  done
' && \
cat OG_EMBOSS_consambig/*.consambig.fa > all_OG_consambig.fasta && \
iqtree2 -s all_OG_consambig.fasta -m MFP -B 1000
