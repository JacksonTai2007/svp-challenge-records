# qi_speed.sh -- run on a node via `bash -s`: per slot, split campaign.log at the first "Qi overlap ON" line (legacy before, overlap after)
# and compare, per sieve dim n, mean seconds per iteration (T column) and mean #replaced; also per-seed wall time from DONE lines.
for s in a b; do
  L=/opt/svp_work/$s/campaign.log; [ -f $L ] || continue
  SPLIT=$(grep -n -m1 "Qi overlap ON" $L | cut -d: -f1); [ -n "$SPLIT" ] || SPLIT=999999999
  echo "=== slot $s (overlap starts at line $SPLIT of $(wc -l < $L))"
  awk -F"|" -v sp=$SPLIT 'NR<sp {m="legacy"} NR>=sp {m="overlap"}
    $1 ~ /^[0-9]+ +[0-9]+ / && NF>=2 {split($1,a," "); split($2,b," "); n=a[1]; k=m SUBSEP n; c[k]++; T[k]+=b[5]; Q[k]+=b[4]; R[k]+=a[13]; ns[n]=1}
    END {for (n in ns) { kl="legacy" SUBSEP n; ko="overlap" SUBSEP n; if (c[kl]>0 && c[ko]>0) printf "n=%s legacy: %d it, T/it=%.2fs Qi/it=%.2fs repl/it=%.0f | overlap: %d it, T/it=%.2fs Qi/it=%.2fs repl/it=%.0f | speedup %.0f%%\n", n, c[kl], T[kl]/c[kl], Q[kl]/c[kl], R[kl]/c[kl], c[ko], T[ko]/c[ko], Q[ko]/c[ko], R[ko]/c[ko], 100*(T[kl]/c[kl])/(T[ko]/c[ko])-100 }}' $L | sort -t= -k2 -n | tail -n 12
  echo "--- per-seed totals (dim, seed, mode, last DONE tot seconds)"
  awk -v sp=$SPLIT '/START_BLITZ/ {match($0,/dim=[0-9]+ seed=[0-9]+/); cur=substr($0,RSTART,RLENGTH); mode=(NR<sp)?"legacy":"overlap"} /DONE #/ {match($0,/tot=[0-9.]+s/); tot[cur]=substr($0,RSTART+4,RLENGTH-5); md[cur]=mode} END {for (k in tot) printf "%s %s tot=%ss\n", k, md[k], tot[k]}' $L | sort | tail -n 14
done
