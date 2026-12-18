import os
import re
from collections import defaultdict

# Diretório dos logs
LOG_DIR = "/afs/cern.ch/user/m/mgeralde/MPI_Z+jets/analysis/MC/output/logs"

# Regex para capturar as estatísticas
pattern = re.compile(
    r"\s*(inclusive|enhanced)/([a-zA-Z0-9_]+):\s*([0-9]+)\s*events,\s*total_w=([0-9.]+)"
)

# Estrutura para armazenar somas
stats = {
    "on": defaultdict(lambda: {"events": 0, "total_w": 0.0}),
    "off": defaultdict(lambda: {"events": 0, "total_w": 0.0}),
}

# Percorre os arquivos
for filename in os.listdir(LOG_DIR):

    if not filename.endswith(".out"):
        continue

    filepath = os.path.join(LOG_DIR, filename)

    # Determina se é on ou off
    if "mpi_on" in filename:
        mode = "on"
    elif "mpi_off" in filename:
        mode = "off"
    else:
        continue

    # Lê arquivo
    with open(filepath, "r") as f:
        for line in f:

            match = pattern.search(line)

            if match:
                category = match.group(1)      # inclusive/enhanced
                observable = match.group(2)    # multiplicity etc
                events = int(match.group(3))
                total_w = float(match.group(4))

                key = f"{category}/{observable}"

                stats[mode][key]["events"] += events
                stats[mode][key]["total_w"] += total_w

# Impressão dos resultados
for mode in ["on", "off"]:

    print("\n" + "="*60)
    print(f"MODO MPI {mode.upper()}")
    print("="*60)

    for key, values in sorted(stats[mode].items()):

        print(
            f"{key:35s} | "
            f"events = {values['events']:10d} | "
            f"total_w = {values['total_w']:12.1f}"
        )
