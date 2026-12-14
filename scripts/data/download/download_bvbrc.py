"""Download multi-species AMR data from BV-BRC and map antibiotics to SMILES.

Usage:
    python scripts/download_bvbrc.py [--output-dir data/real/raw]
    python scripts/download_bvbrc.py --species-taxon 562 727
    python scripts/download_bvbrc.py --single-species   # legacy E. coli only
"""

import argparse
import json
import logging
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ======================================================================
# Hardcoded SMILES for common antibiotics (PubChem canonical SMILES)
# ======================================================================
ANTIBIOTIC_SMILES = {
    # --- Aminoglycosides ---
    "amikacin": "C(CC(C(=O)O)N)CN.OC1C(OC(C1O)CO)OC2C(OC(C2O)OC3C(C(C(C(O3)CO)O)N)O)CO.O",
    "gentamicin": "CC(C1CCC(C(O1)OC2C(CC(C(C2O)OC3C(C(C(CO3)N)O)N)N)N)N)NC",
    "kanamycin": "C1C(C(C(C(C1N)OC2C(C(C(C(O2)CO)O)N)O)O)OC3C(C(C(C(O3)CO)O)O)N)N",
    "neomycin": "C1C(C(C(C(C1N)OC2C(C(C(C(O2)CO)O)N)O)OC3C(C(C(O3)CO)O)OC4C(C(C(C(O4)CN)O)O)N)O)N",
    "netilmicin": "CCNC1CC(C(OC1OC2C(CC(C(C2O)OC3C(C(C(CO3)N)O)N)N)N)CO)N",
    "tobramycin": "C1C(C(C(C(C1N)OC2C(C(C(C(O2)CO)O)N)O)O)OC3C(CC(C(O3)CN)O)N)N",
    "streptomycin": "CC1(C(C(C(O1)OC2C(C(C(C(C2O)O)NC(=N)N)O)OC3C(C(C(C(O3)CO)O)O)NC)(O)C=O)O)O",
    "paromomycin": "C1C(C(C(C(C1N)OC2C(C(C(C(O2)CO)O)O)N)OC3C(C(C(O3)CO)OC4C(C(C(C(O4)CN)O)O)N)O)O)N",
    "sisomicin": "CC1(COC(C(C1NC)O)OC2C(CC(C(C2O)OC3C(CC=C(O3)CN)N)N)N)O",
    "plazomicin": "CC1(COC(C(C1NC)O)OC2C(CC(C(C2O)OC3C(CC=C(O3)CNCCO)N)N)NC(=O)C(CCN)O)O",
    # --- Penicillins ---
    "amoxicillin": "CC1(C(N2C(S1)C(C2=O)NC(=O)C(C3=CC=C(C=C3)O)N)C(=O)O)C",
    "ampicillin": "CC1(C(N2C(S1)C(C2=O)NC(=O)C(C3=CC=CC=C3)N)C(=O)O)C",
    "carbenicillin": "OC(=O)C(C1=CC=CC=C1)C(=O)NC2C3SC(C)(C)C(N3C2=O)C(O)=O",
    "penicillin": "CC1(C(N2C(S1)C(C2=O)NC(=O)CC3=CC=CC=C3)C(=O)O)C",
    "penicillin g": "CC1(C(N2C(S1)C(C2=O)NC(=O)CC3=CC=CC=C3)C(=O)O)C",
    "penicillin v": "CC1(C(N2C(S1)C(C2=O)NC(=O)COC3=CC=CC=C3)C(=O)O)C",
    "piperacillin": "CC1(C(N2C(S1)C(C2=O)NC(=O)C(C3=CC=CC=C3)NC(=O)N4CCNC(=O)C4)C(=O)O)C",
    "oxacillin": "CC1=C(C(=NO1)C2=CC=CC=C2)C(=O)NC3C4N(C3=O)C(C(S4)(C)C)C(=O)O",
    "dicloxacillin": "CC1=C(C(=NO1)C2=C(C=CC=C2Cl)Cl)C(=O)NC3C4N(C3=O)C(C(S4)(C)C)C(=O)O",
    "cloxacillin": "CC1=C(C(=NO1)C2=CC=CC=C2Cl)C(=O)NC3C4N(C3=O)C(C(S4)(C)C)C(=O)O",
    "nafcillin": "CCOC1=C(C2=CC=CC=C2C=C1)C(=O)NC3C4N(C3=O)C(C(S4)(C)C)C(=O)O",
    "methicillin": "CC1(C(N2C(S1)C(C2=O)NC(=O)C3=C(C=CC=C3OC)OC)C(=O)O)C",
    "mecillinam": "CC1(C(N2C(S1)C(C2=O)N=CN3CCCCCC3)C(=O)O)C",
    "pivmecillinam": "CC1(C(N2C(S1)C(C2=O)N=CN3CCCCCC3)C(=O)OCOC(=O)C(C)(C)C)C",
    "temocillin": "CC1(C(N2C(S1)C(C2=O)NC(=O)C(C3=CC=CS3)(C(=O)O)OC)C(=O)O)C",
    "ticarcillin": "CC1(C(N2C(S1)C(C2=O)NC(=O)C(C3=CC=CS3)C(=O)O)C(=O)O)C",
    # --- Cephalosporins ---
    "cefalexin": "CC1=C(N2C(C(C2=O)NC(=O)C(C3=CC=CC=C3)N)SC1)C(=O)O",
    "cefadroxil": "CC1=C(N2C(C(C2=O)NC(=O)C(C3=CC=C(C=C3)O)N)SC1)C(=O)O",
    "cefalotin": "CC(=O)OCC1=C(N2C(C(C2=O)NC(=O)CC3=CC=CS3)SC1)C(=O)O",
    "cephalothin": "CC(=O)OCC1=C(N2C(C(C2=O)NC(=O)CC3=CC=CS3)SC1)C(=O)O",
    "cephalexin": "CC1=C(N2C(C(C2=O)NC(=O)C(C3=CC=CC=C3)N)SC1)C(=O)O",
    "cefazolin": "CC1=NN=C(S1)SCC2=C(N3C(C(C3=O)NC(=O)CN4C=NN=N4)SC2)C(=O)O",
    "cefaclor": "C1C(=C(N2C(S1)C(C2=O)NC(=O)C(C3=CC=CC=C3)N)C(=O)O)Cl",
    "cefepime": "C[N+]1(CCCC1)CC2=C(N3C(C(C3=O)NC(=O)/C(=N\\OC)/C4=CSC(=N4)N)SC2)C(=O)[O-]",
    "cefotaxime": "CC(=O)OCC1=C(N2C(C(C2=O)NC(=O)/C(=N\\OC)/C3=CSC(=N3)N)SC1)C(=O)O",
    "cefoxitin": "COC1(C2CC3=C(C2S1C4CC(=O)N4C3=O)C(=O)O)NC(=O)CS",
    "cefpodoxime": "COC1=C(N2C(C(C2=O)NC(=O)C(=NOC)C3=CSC(=N3)N)SC1)C(=O)O",
    "ceftazidime": "CC(C)(C(=O)O)/C(=N\\OC)/C(=O)NC1C2SCC(=C(N2C1=O)C(=O)O)C[N+]3=CC=CC=C3",
    "ceftriaxone": "CN1C(=NC(=O)C(=O)N1)SCC2=C(N3C(C(C3=O)NC(=O)/C(=N\\OC)/C4=CSC(=N4)N)SC2)C(=O)O",
    "cefuroxime": "CO/N=C(\\C(=O)NC1C2SCC(=C(N2C1=O)C(=O)O)COC(=O)N)/C3=CC=CO3",
    "cefotetan": "CC1(C(N2C(S1(=O)=O)CC(=C2C(=O)O)CSC3=NN=NN3C)NC(=O)C(=NOC)C4=CSC(=N4)N)C(=O)O",
    "ceftaroline": "CC1=C(N2C(C(C2=O)NC(=O)/C(=N\\OCC(=O)O)/C3=CSC(=N3)N)SC1C4=CC=NC(=N4)C5=CC=CC=C5)C(=O)[O-]",
    "ceftaroline fosamil": "CCON=C(C1=NSC(=N1)NP(=O)(O)O)C(=O)NC2C3N(C2=O)C(=C(CS3)SC4=NC(=CS4)C5=CC=[N+](C=C5)C)C(=O)[O-]",
    "ceftibuten": "OC(=O)/C=C\\C1=C(N2C(CC2=O)SC1)C(=O)O",
    "cefdinir": "C=CC1=C(N2C(C(C2=O)NC(=O)C(=NO)C3=CSC(=N3)N)SC1)C(=O)O",
    "cefixime": "C=CC1=C(N2C(C(C2=O)NC(=O)C(=NOCC(=O)O)C3=CSC(=N3)N)SC1)C(=O)O",
    "cefamandole": "CN1C(=NN=N1)SCC2=C(N3C(C(C3=O)NC(=O)C(C4=CC=CC=C4)O)SC2)C(=O)O",
    "cefmetazole": "CN1C(=NN=N1)SCC2=C(N3C(C(C3=O)(NC(=O)CSCC#N)OC)SC2)C(=O)O",
    "cefoperazone": "CCN1CCN(C(=O)C1=O)C(=O)NC(C2=CC=C(C=C2)O)C(=O)NC3C4N(C3=O)C(=C(CS4)CSC5=NN=NN5C)C(=O)O",
    "cefpirome": "CON=C(C1=CSC(=N1)N)C(=O)NC2C3N(C2=O)C(=C(CS3)C[N+]4=CC=CC5=C4CCC5)C(=O)[O-]",
    "cefprozil": "CC=CC1=C(N2C(C(C2=O)NC(=O)C(C3=CC=C(C=C3)O)N)SC1)C(=O)O",
    "cefsulodin": "C1C(=C(N2C(S1)C(C2=O)NC(=O)C(C3=CC=CC=C3)S(=O)(=O)O)C(=O)[O-])C[N+]4=CC=C(C=C4)C(=O)N",
    "ceftizoxime": "CON=C(C1=CSC(=N1)N)C(=O)NC2C3N(C2=O)C(=CCS3)C(=O)O",
    "ceftobiprole": "C1CNCC1N2CCC(=CC3=C(N4C(C(C4=O)NC(=O)C(=NO)C5=NSC(=N5)N)SC3)C(=O)O)C2=O",
    "ceftolozane": "CC(C)(C(=O)O)ON=C(C1=NSC(=N1)N)C(=O)NC2C3N(C2=O)C(=C(CS3)C[N+]4=CC(=C(N4C)N)NC(=O)NCCN)C(=O)[O-]",
    "cefiderocol": "CC(C)(C(=O)O)ON=C(C1=CSC(=N1)N)C(=O)NC2C3N(C2=O)C(=C(CS3)C[N+]4(CCCC4)CCNC(=O)C5=C(C(=C(C=C5)O)O)Cl)C(=O)[O-]",
    # --- Carbapenems ---
    "doripenem": "CC1C2C(C(=O)N2C(=C1SC3CC(NC3)C(=O)NS(=O)(=O)N)C(=O)O)C(C)O",
    "ertapenem": "CC1C2C(C(=O)N2C(=C1SC3CC(NC3)C(=O)NC4=CC=CC(=C4)C(=O)O)C(=O)O)C(C)O",
    "imipenem": "C1C(=C(N2C1C(C2=O)C(C)O)C(=O)O)SCCN=CN",
    "meropenem": "CC1C2C(C(=O)N2C(=C1SC3CC(NC3)C(=O)N(C)C)C(=O)O)C(C)O",
    "biapenem": "CC1C2C(C(=O)N2C(=C1SC3CN4C=NC=[N+]4C3)C(=O)[O-])C(C)O",
    "panipenem": "CC(C1C2CC(=C(N2C1=O)C(=O)O)SC3CCN(C3)C(=N)C)O",
    # --- Beta-lactamase inhibitors ---
    "avibactam": "C1CC(N2CC1N(C2=O)OS(=O)(=O)O)C(=O)N",
    "vaborbactam": "B1(C(CCC(O1)CC(=O)O)NC(=O)CC2=CC=CS2)O",
    "relebactam": "C1CC(N2CC1N(C2=O)OS(=O)(=O)O)C(=O)NC3CCNCC3",
    # --- Fluoroquinolones ---
    "ciprofloxacin": "C1CC1N2C=C(C(=O)C3=CC(=C(C=C32)N4CCNCC4)F)C(=O)O",
    "levofloxacin": "CC1COC2=C3N1C=C(C(=O)C3=CC(=C2N4CCN(CC4)C)F)C(=O)O",
    "moxifloxacin": "COC1=C2C(=CC(=C1N3CC4CCCNC4C3)F)C(=O)C(=CN2C5CC5)C(=O)O",
    "nalidixic acid": "CCC1=CC2=C(N=C1)N(C=C(C2=O)C(=O)O)C",
    "norfloxacin": "CCNC1=CC2=C(CC(C(=O)C2=CN1C3CC3)C(=O)O)F",
    "ofloxacin": "CC1COC2=C3N1C=C(C(=O)C3=CC(=C2N4CCN(CC4)C)F)C(=O)O",
    "enrofloxacin": "CCN1CCN(CC1)C2=C(C=C3C(=C2)N(C=C(C3=O)C(=O)O)C4CC4)F",
    "pefloxacin": "CCN1C=C(C(=O)C2=CC(=C(C=C21)N3CCN(CC3)C)F)C(=O)O",
    "gatifloxacin": "CC1CN(CCN1)C2=C(C=C3C(=C2OC)N(C=C(C3=O)C(=O)O)C4CC4)F",
    "delafloxacin": "C1C(CN1C2=C(C=C3C(=C2Cl)N(C=C(C3=O)C(=O)O)C4=C(C=C(C(=N4)N)F)F)F)O",
    "lomefloxacin": "CCN1C=C(C(=O)C2=CC(=C(C(=C21)F)N3CCNC(C3)C)F)C(=O)O",
    "sparfloxacin": "CC1CN(CC(N1)C)C2=C(C(=C3C(=C2F)N(C=C(C3=O)C(=O)O)C4CC4)N)F",
    "clinafloxacin": "C1CC1N2C=C(C(=O)C3=CC(=C(C(=C32)Cl)N4CCC(C4)N)F)C(=O)O",
    # --- Macrolides ---
    "azithromycin": "CCC1C(C(C(N(CC(CC(C(C(C(C(C(=O)O1)C)OC2CC(C(C(O2)C)O)(C)OC)C)OC3C(C(CC(O3)C)N(C)C)O)(C)O)C)C)C)O)(C)O",
    "clarithromycin": "CCC1C(C(C(C(=O)C(CC(C(C(C(C(C(=O)O1)C)OC2CC(C(C(O2)C)O)(C)OC)C)OC3C(C(CC(O3)C)N(C)C)O)(C)OC)C)C)O)(C)O",
    "erythromycin": "CCC1C(C(C(C(=O)C(CC(C(C(C(C(C(=O)O1)C)OC2CC(C(C(O2)C)O)(C)OC)C)OC3C(C(CC(O3)C)N(C)C)O)(C)O)C)C)O)(C)O",
    "roxithromycin": "CCC1C(C(C(C(=NOCOCCOC)C(CC(C(C(C(C(C(=O)O1)C)OC2CC(C(C(O2)C)O)(C)OC)C)OC3C(C(CC(O3)C)N(C)C)O)(C)O)C)C)O)(C)O",
    "telithromycin": "CCC1C2(C(C(C(=O)C(CC(C(C(C(=O)C(C(=O)O1)C)C)OC3C(C(CC(O3)C)N(C)C)O)(C)OC)C)C)N(C(=O)O2)CCCCN4C=C(N=C4)C5=CN=CC=C5)C",
    "josamycin": "CC1CC=CC=CC(C(CC(C(C(C(CC(=O)O1)OC(=O)C)OC)OC2C(C(C(C(O2)C)OC3CC(C(C(O3)C)OC(=O)CC(C)C)(C)O)N(C)C)O)CC=O)C)O",
    "spiramycin": "CC1CC=CC=CC(C(CC(C(C(C(CC(=O)O1)O)OC)OC2C(C(C(C(O2)C)OC3CC(C(C(O3)C)O)(C)O)N(C)C)O)CC=O)C)OC4CCC(C(O4)C)N(C)C",
    "fidaxomicin": "CCC1C=C(C(CC=CC=C(C(=O)OC(CC=C(C=C(C1OC2C(C(C(C(O2)(C)C)OC(=O)C(C)C)O)O)C)C)C(C)O)COC3C(C(C(C(O3)C)OC(=O)C4=C(C(=C(C(=C4O)Cl)O)Cl)CC)O)OC)O)C",
    # --- Tetracyclines ---
    "doxycycline": "CC1C2C(C3C(C(=O)C(=C(C3(C(=O)C2=C(C4=C1C=CC=C4O)O)O)O)C(=O)N)N(C)C)O",
    "minocycline": "CN(C)C1C(C(C2=C(C3=CC=CC(=C3C(=C2C1=O)O)O)C(=O)N)O)N(C)C",
    "oxytetracycline": "CC1(C2CC3C(C(=O)C(=C(C3(C(=O)C2=C(C4=C1C=CC=C4O)O)O)O)C(=O)N)N(C)C)O",
    "tetracycline": "CC1(C2CC3C(C(=O)C(=C(C3(C(=O)C2=C(C4=C1C=CC=C4O)O)O)O)C(=O)N)N(C)C)O",
    "tigecycline": "CC(C)(C)NCC1=CC=C(C=C1)NC(=O)CN2C(=O)C3=C(C=CC=C3N)C2=O",
    "demeclocycline": "CN(C)C1C2CC3C(C4=C(C=CC(=C4C(=C3C(=O)C2(C(=C(C1=O)C(=O)N)O)O)O)O)Cl)O",
    "eravacycline": "CN(C)C1C2CC3CC4=C(C=C(C(=C4C(=C3C(=O)C2(C(=C(C1=O)C(=O)N)O)O)O)O)NC(=O)CN5CCCC5)F",
    "omadacycline": "CC(C)(C)CNCC1=CC(=C2CC3CC4C(C(=O)C(=C(C4(C(=O)C3=C(C2=C1O)O)O)O)C(=O)N)N(C)C)N(C)C",
    # --- Glycopeptides ---
    "teicoplanin": "CC1C(C(CC(O1)OC2C(C(C(OC2OC3=CC=C4C(=C3Cl)OC5=CC=CC(=C5)C(=O)NC(CC(=O)N)C(=O)NC4=O)CO)O)O)(C)N)O",
    "vancomycin": "CC1C(C(CC(O1)OC2C(C(C(OC2OC3=C4C=C5C=C3OC6=C(C=C(C=C6)C(C(C(=O)NC(C(=O)NC5C(=O)NC7C8=CC(=C(C=C8)O)C9=C(C=C(C=C9O)O)C(NC(=O)C(C(C1=CC(=C(O4)C=C1)Cl)O)NC7=O)C(=O)O)CC(=O)N)NC(=O)C(CC(C)C)NC)O)Cl)CO)O)O)(C)N)O",
    "dalbavancin": "CC(C)CCCCCCCCC(=O)NC1C(C(C(OC1OC2=C3C=C4C=C2OC5=C(C=C(C=C5)C(C6C(=O)NC(C7=C(C(=CC(=C7)O)OC8C(C(C(C(O8)CO)O)O)O)C9=C(C=CC(=C9)C(C(=O)N6)NC(=O)C4NC(=O)C1C2=C(C(=CC(=C2)OC2=C(C=CC(=C2)C(C(=O)NC(CC2=CC=C(O3)C=C2)C(=O)N1)NC)O)O)Cl)O)C(=O)NCCCN(C)C)O)Cl)C(=O)O)O)O",
    "oritavancin": "CC1C(C(CC(O1)OC2C3C(=O)NC(C4=C(C(=CC(=C4)O)O)C5=C(C=CC(=C5)C(C(=O)N3)NC(=O)C6C7=CC(=C(C=C8)O)C9=C(C(=C(C=C9C(NC(=O)C(C(C1=CC(=C(O4)C=C1)Cl)O)NC7=O)C(=O)O)O)CNCP(=O)(O)O)O)CC(=O)N)NC(=O)C(CC(C)C)NC)O)Cl)CO)O)O)C",
    "telavancin": "CCCCCCCCCCNCCNC1(CC(OC(C1O)C)OC2C(C(C(OC2OC3=C4C=C5C=C3OC6=C(C=C(C=C6)C(C(C(=O)NC(C(=O)NC5C(=O)NC7C8=CC(=C(C=C8)O)C9=C(C(=C(C=C9C(NC(=O)C(C(C1=CC(=C(O4)C=C1)Cl)O)NC7=O)C(=O)O)O)CNCP(=O)(O)O)O)CC(=O)N)NC(=O)C(CC(C)C)NC)O)Cl)CO)O)O)C",
    # --- Streptogramins ---
    "quinupristin": "CCC1C(=O)N2CCCC2C(=O)N(C(C(=O)N3CC(C(=O)CC3C(=O)NC(C(=O)OC(C(C(=O)N1)NC(=O)C4=C(C=CC=N4)O)C)C5=CC=CC=C5)CSC6CN7CCC6CC7)CC8=CC=C(C=C8)N(C)C)C",
    "dalfopristin": "CCN(CC)CCS(=O)(=O)C1CCN2C1C(=O)OC(C(C=CC(=O)NCC=CC(=CC(CC(=O)CC3=NC(=CO3)C2=O)O)C)C)C(C)C",
    "pristinamycin": "CCC1C(=O)N2CCCC2C(=O)N(C(C(=O)N3CCC(=O)CC3C(=O)NC(C(=O)OC(C(C(=O)N1)NC(=O)C4=C(C=CC=N4)O)C)C5=CC=CC=C5)CC6=CC=CC=C6)C.CC1C=CC(=O)NCC=CC(=CC(CC(=O)CC2=NC(=CO2)C(=O)N3CCC=C3C(=O)OC1C(C)C)O)C",
    "virginiamycin": "CCC1C(=O)N2CCCC2C(=O)N(C(C(=O)N3CCC(=O)CC3C(=O)NC(C(=O)OC(C(C(=O)N1)NC(=O)C4=C(C=CC=N4)O)C)C5=CC=CC=C5)CC6=CC=CC=C6)C.CC1C=CC(=O)NCC=CC(=CC(CC(=O)CC2=NC(=CO2)C(=O)N3CCC=C3C(=O)OC1C(C)C)O)C",
    # --- Oxazolidinones ---
    "linezolid": "CC(=O)NCC1=CC(=CC(=C1)N2CCOCC2)N3C(=O)OCC3C",
    "tedizolid": "CN1N=C(N=N1)C2=NC=C(C=C2)C3=C(C=C(C=C3)N4CC(OC4=O)CO)F",
    # --- Pleuromutilins ---
    "lefamulin": "CC1CCC23CCC(=O)C2C1(C(CC(C(C3C)O)(C)C=C)OC(=O)CSC4CCC(CC4O)N)C",
    # --- Other ---
    "aztreonam": "CC1C(C(=O)N1S(=O)(=O)O)NC(=O)C(=NOC(C)(C)C(=O)O)C2=CSC(=N2)N",
    "chloramphenicol": "OC(C(NC(=O)C(Cl)Cl)CO)C1=CC=C([N+]([O-])=O)C=C1",
    "thiamphenicol": "CS(=O)(=O)C1=CC=C(C=C1)C(C(CO)NC(=O)C(Cl)Cl)O",
    "clindamycin": "CCCC1CC(N(C1)C)C(=O)NC(C2C(C(C(C(O2)SC)O)O)O)C(C)Cl",
    "colistin": "CCC(C)CCCC(=O)NC(CC(=O)N)C(=O)NC(CC(=O)N)C(=O)NC(CC1=CC=CC=C1)C(=O)NC(CC(C)C)C(=O)NC(CC(=O)O)C(=O)NC(CC(=O)N)C(=O)NC(CCCCN)C(=O)NC(CC(=O)N)C(=O)NC(CCCCN)C(=O)O",
    "daptomycin": "CCCCCCCCCC(=O)NC(CC1=CNC2=CC=CC=C21)C(=O)NC(CC(=O)N)C(=O)NC(CC(=O)O)C(=O)NC(CCCN)C(=O)NC(CC(=O)O)C(=O)NCC(=O)NC(CC(=O)O)C(=O)NC(C(CC(=O)O)O)C(=O)NC(CCCN)C(=O)NC(CC(=O)O)C(=O)NC(CC3=CC=CC=C3)C(=O)O",
    "florfenicol": "OC(C(NC(=O)C(Cl)F)CS(=O)C)C1=CC=C(Cl)C=C1",
    "fosfomycin": "CC1C(O1)P(=O)(O)O",
    "fusidic acid": "CC1C2CCC3(C(C2(CCC1O)C)C(CC4C3(CC(C4=C(CCC=C(C)C)C(=O)O)OC(=O)C)C)O)C",
    "lincomycin": "CCCC1CC(N(C1)C)C(=O)NC(C(C2C(C(C(C(O2)SC)O)O)O)O)C(C)C",
    "metronidazole": "CC1=NC=C(N1CCO)[N+](=O)[O-]",
    "mupirocin": "CC(C1C(O1)CC2COC(C(C2O)O)CC(=CC(=O)OCCCCCCCCC(=O)O)C)C(C)O",
    "nitrofurantoin": "C1=C(OC(=C1)/C=N/N2C(=O)NC(=O)C2)[N+](=O)[O-]",
    "polymyxin b": "CCC(C)CCCC(=O)NC(CC(=O)N)C(=O)NC(CC(=O)N)C(=O)NC(CC1=CC=CC=C1)C(=O)NC(CC(C)C)C(=O)NC(CC(=O)O)C(=O)NC(CC(=O)N)C(=O)NC(CCCCN)C(=O)NC(CC(=O)N)C(=O)NC(CCCCN)C(=O)O",
    "bacitracin": "CCC(C)C1C(=O)NC(C(=O)NC(C(=O)NC(C(=O)NC(C(=O)NCCCCC(C(=O)NC(C(=O)N1)CCCN)NC(=O)C(C(C)CC)NC(=O)C(CCC(=O)O)NC(=O)C(CC(C)C)NC(=O)C2CSC(=N2)C(C(C)CC)N)CC(=O)N)CC(=O)O)CC3=CN=CN3)CC4=CC=CC=C4",
    "ramoplanin": "CCCC=CC=CC(=O)NC(CC(=O)N)C(=O)NC(CC(=O)N)C(=O)NC(C1CCC(CC1)O)C(=O)NC(CCCN)C(=O)NC(C(C)O)C(=O)NC(C2CCC(CC2)O)C(=O)NC(C3CCC(CC3)O)C(=O)NC(C(C)O)C(=O)NC(CC4=CC=CC=C4)C(=O)NC(CCCN)C(=O)NC(C5CCC(CC5)O)C(=O)NC(C(C)O)C(=O)NC(C6CCC(CC6)O)C(=O)NCC(=O)NC(CC(C)C)C(=O)NC(C)C(=O)NC(C7CCC(C(C7)Cl)O)C(=O)O",
    "rifampin": "CC1C=CC=C(C(=O)NC2=C(C3=C(C4=C2OC(=CC4=O)/C=C/C(C(C(C(C(C(C1O)C)O)C)OC5CC(C(C(O5)C)O)(C)OC)C)OC)C(=C3O)C)O)/C=N/N6CCN(CC6)C",
    "rifabutin": "CC1C=CC=C(C(=O)NC2=C(C3=C(C4=C(C(=C3O)C)OC(C4=O)(OC=CC(C(C(C(C(C(C1O)C)O)C)OC(=O)C)C)OC)C)C5=NC6(CCN(CC6)CC(C)C)N=C25)O)C",
    "rifaximin": "CC1C=CC=C(C(=O)NC2=C(C3=C(C4=C(C(=C3O)C)OC(C4=O)(OC=CC(C(C(C(C(C(C1O)C)O)C)OC(=O)C)C)OC)C)C5=C2N6C=CC(=CC6=N5)C)O)C",
    "spectinomycin": "CNC1CC(C2C(O1)C(C(C(O2)O)(C)O)NC)O",
    "sulfamethoxazole": "CC1=CC(=NO1)NS(=O)(=O)C2=CC=C(C=C2)N",
    "sulfisoxazole": "CC1=C(C(=NO1)C)NS(=O)(=O)C2=CC=C(C=C2)N",
    "trimethoprim": "COC1=CC(=CC(=C1OC)OC)CC2=CN=C(N=C2N)N",
}

# ======================================================================
# Multi-species ESKAPE+ configuration
# ======================================================================
ESKAPE_SPECIES = {
    562:  "Escherichia coli",
    1313: "Streptococcus pneumoniae",
    573:  "Klebsiella pneumoniae",
    590:  "Salmonella enterica",
    485:  "Neisseria gonorrhoeae",
    1280: "Staphylococcus aureus",
    470:  "Acinetobacter baumannii",
    1352: "Enterococcus faecium",
    287:  "Pseudomonas aeruginosa",
    1351: "Enterococcus faecalis",
    727:  "Haemophilus influenzae",
}

# ======================================================================
# Drug name typo corrections (BV-BRC known errors)
# Values of None mean "exclude this entry entirely"
# ======================================================================
DRUG_NAME_CORRECTIONS = {
    "ceftarolin": "ceftaroline",
    "tgecycline": "tigecycline",
    "trimotheprim": "trimethoprim",
    "phosphomycin": "fosfomycin",
    "geamycin": "gentamicin",
    "aminogycosides": None,
    "azidothymidine": None,
    "extended spectrum beta lactamase": None,
    "extended spectrum beta-lactamase": None,
    "publicatiion": None,
    "esbl": None,
}

# Antibiotics to exclude (combinations, drug classes, or unmappable names)
EXCLUDE_PATTERNS = [
    r"/",  # combination drugs like "amoxicillin/clavulanic acid"
    r"^beta-lactams?$", r"^fluoroquinolones?$", r"^macrolides?$", r"^sulfonamides?$",
    r"^aminoglycosides?$", r"^carbapenems?$", r"^cephalosporins?$", r"^quinolones?$",
    r"^penams?$", r"^glycopeptides?$", r"^phenicols?$", r"^tetracyclines(\s+class)?$",
    r"^lincosamides?$", r"^polymyxins?$", r"^monobactams?$", r"^oxazolidinones?$",
    r"^lipopeptides?$", r"^rifamycins?$", r"^nitrofurans?$", r"^streptogramins?$",
    r"^pleuromutilins?$", r"^diaminopyrimidines?$",
    r"^extended spectrum beta.lactamase",
    r"^methicillin res",
    r"^penicillinase",
]


def normalize_drug_name(name: str) -> str | None:
    """Normalize drug name: fix typos, standardize casing.

    Returns corrected name, or None if the name should be excluded.
    """
    name_clean = name.strip().lower()

    # Apply typo corrections
    if name_clean in DRUG_NAME_CORRECTIONS:
        corrected = DRUG_NAME_CORRECTIONS[name_clean]
        if corrected is None:
            return None
        return corrected

    return name_clean


def download_bvbrc_amr(taxon_id: int = 562, max_records: int = 500000) -> pd.DataFrame:
    """Download AMR phenotype data from BV-BRC API."""
    base = "https://www.bv-brc.org/api/genome_amr/"
    fields = (
        "genome_id,genome_name,taxon_id,antibiotic,"
        "resistant_phenotype,measurement,measurement_value,"
        "measurement_unit,laboratory_typing_method"
    )

    all_records = []
    offset = 0
    page_size = 25000

    while offset < max_records:
        query = (
            f"?and(eq(evidence,%22Laboratory%20Method%22),"
            f"eq(taxon_id,{taxon_id}))"
            f"&select({fields})"
            f"&limit({page_size},{offset})"
            f"&http_accept=application/json"
        )
        url = base + query
        log.info("Fetching offset=%d ...", offset)

        try:
            resp = requests.get(url, timeout=120)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            log.error("API error at offset %d: %s", offset, e)
            break

        if not data:
            log.info("No more data at offset=%d", offset)
            break

        all_records.extend(data)
        log.info("  Got %d records (total=%d)", len(data), len(all_records))

        if len(data) < page_size:
            break
        offset += page_size
        time.sleep(0.5)

    df = pd.DataFrame(all_records)
    log.info("Total downloaded: %d records", len(df))
    return df


def download_multi_species(
    species_dict: dict[int, str],
    max_records_per_species: int = 500000,
) -> pd.DataFrame:
    """Download AMR data for multiple species from BV-BRC.

    Returns concatenated DataFrame with species_name column.
    """
    all_dfs = []

    for taxon_id, species_name in species_dict.items():
        log.info("=" * 60)
        log.info("Downloading: %s (taxon_id=%d)", species_name, taxon_id)
        log.info("=" * 60)

        df = download_bvbrc_amr(taxon_id, max_records_per_species)

        if df.empty:
            log.warning("No data for %s (taxon_id=%d)", species_name, taxon_id)
            continue

        df["taxon_id"] = taxon_id
        df["species_name"] = species_name

        log.info("  %s: %d records, %d unique antibiotics",
                 species_name, len(df), df["antibiotic"].nunique())
        all_dfs.append(df)

        time.sleep(1.0)

    if not all_dfs:
        return pd.DataFrame()

    combined = pd.concat(all_dfs, ignore_index=True)
    log.info("Total combined: %d records from %d species", len(combined), len(all_dfs))
    return combined


# ======================================================================
# Genome Feature Download (BV-BRC sp_gene API)
# ======================================================================
def download_specialty_genes(
    genome_ids: list[str],
    batch_size: int = 100,
) -> pd.DataFrame:
    """Download AMR specialty gene annotations from BV-BRC sp_gene API.

    Returns raw DataFrame with columns: genome_id, gene, product, source, etc.
    """
    base = "https://www.bv-brc.org/api/sp_gene/"
    fields = "genome_id,gene,product,source,evidence,antibiotics_class"

    all_records = []
    total_batches = (len(genome_ids) + batch_size - 1) // batch_size

    for i in range(0, len(genome_ids), batch_size):
        batch = genome_ids[i:i + batch_size]
        batch_num = i // batch_size + 1
        id_list = ",".join(str(gid) for gid in batch)

        # Paginate within each batch
        offset = 0
        while True:
            query = (
                f"?and(eq(property,%22Antibiotic%20Resistance%22),"
                f"in(genome_id,({id_list})))"
                f"&select({fields})"
                f"&limit(25000,{offset})"
                f"&http_accept=application/json"
            )
            url = base + query
            log.info("sp_gene batch %d/%d (offset=%d) ...", batch_num, total_batches, offset)

            try:
                resp = requests.get(url, timeout=120)
                resp.raise_for_status()
                data = resp.json()
                all_records.extend(data)

                if len(data) < 25000:
                    break
                offset += 25000
            except Exception as e:
                log.error("sp_gene API error at batch %d: %s", batch_num, e)
                break

            time.sleep(0.5)

        time.sleep(0.5)

    if not all_records:
        log.warning("No specialty genes downloaded")
        return pd.DataFrame(columns=["genome_id", "gene", "product"])

    df = pd.DataFrame(all_records)
    log.info("Downloaded %d specialty gene annotations", len(df))
    return df


def build_genome_feature_matrix(
    sp_gene_df: pd.DataFrame,
    all_genome_ids: list[str],
) -> pd.DataFrame:
    """Convert sp_gene records to binary genome x gene matrix.

    Returns wide-format DataFrame with isolate_id as first column,
    followed by binary (0/1) gene presence columns.
    """
    if sp_gene_df.empty:
        return pd.DataFrame({"isolate_id": all_genome_ids})

    df = sp_gene_df.copy()

    # Create clean gene name: prefer 'gene' field, fall back to 'product'
    df["gene_name"] = df["gene"].fillna("").astype(str).str.strip()
    mask_empty = df["gene_name"].isin(["", "nan", "None"])
    df.loc[mask_empty, "gene_name"] = (
        df.loc[mask_empty, "product"].fillna("unknown").astype(str)
    )

    # Clean gene names
    df["gene_name"] = (
        df["gene_name"]
        .str.lower()
        .str.replace(r"[^a-z0-9_]", "_", regex=True)
        .str.strip("_")
    )

    # Drop duplicates: one genome can have multiple annotations for same gene
    df = df[["genome_id", "gene_name"]].drop_duplicates()
    df["value"] = 1

    # Pivot to wide format
    matrix = df.pivot_table(
        index="genome_id", columns="gene_name", values="value",
        fill_value=0, aggfunc="max",
    ).reset_index()

    # Include genomes with no genes (add missing rows as all-zero)
    all_ids = pd.DataFrame({"genome_id": [str(gid) for gid in all_genome_ids]})
    matrix["genome_id"] = matrix["genome_id"].astype(str)
    matrix = all_ids.merge(matrix, on="genome_id", how="left").fillna(0)

    # Rename to project schema
    matrix = matrix.rename(columns={"genome_id": "isolate_id"})

    # Cast features to int8 (binary, saves memory)
    feat_cols = [c for c in matrix.columns if c != "isolate_id"]
    matrix[feat_cols] = matrix[feat_cols].astype(np.int8)

    log.info("Genome feature matrix: %d isolates x %d genes", len(matrix), len(feat_cols))
    return matrix


def fetch_smiles_pubchem(name: str) -> str | None:
    """Fetch canonical SMILES from PubChem by compound name."""
    url = (
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{requests.utils.quote(name)}/property/CanonicalSMILES/JSON"
    )
    try:
        resp = requests.get(url, timeout=15)
        if resp.ok:
            data = resp.json()
            props = data["PropertyTable"]["Properties"][0]
            return props.get("CanonicalSMILES") or props.get("ConnectivitySMILES")
    except Exception:
        pass
    return None


def fetch_and_validate_smiles(name: str) -> str | None:
    """Fetch SMILES from PubChem and validate it standardizes with RDKit."""
    smi = fetch_smiles_pubchem(name)
    if smi is None:
        return None
    try:
        from rdkit import Chem
        from rdkit.Chem.SaltRemover import SaltRemover
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        Chem.SanitizeMol(mol)
        remover = SaltRemover()
        mol = remover.StripMol(mol, dontRemoveEverything=True)
        std = Chem.MolToSmiles(mol, isomericSmiles=True)
        if std and len(std) > 2:
            return smi
    except Exception:
        pass
    return None


def is_excluded(name: str) -> bool:
    """Check if antibiotic name should be excluded."""
    name_lower = name.lower().strip()
    for pat in EXCLUDE_PATTERNS:
        if re.search(pat, name_lower):
            return True
    return False


def map_antibiotics_to_smiles(antibiotic_names: list[str]) -> dict[str, str]:
    """Map a list of antibiotic names to SMILES strings.

    Names are already expected to be normalized (lowercase, typo-corrected).
    """
    smiles_map = {}
    missed = []

    for name in sorted(set(antibiotic_names)):
        name_clean = name.strip().lower()

        # Try hardcoded map first (overrides exclude patterns)
        if name_clean in ANTIBIOTIC_SMILES:
            smiles_map[name] = ANTIBIOTIC_SMILES[name_clean]
            continue

        if is_excluded(name_clean):
            log.info("  Excluded: %s", name)
            continue

        # Try PubChem with validation
        smi = fetch_and_validate_smiles(name_clean)
        if smi:
            smiles_map[name] = smi
            log.info("  PubChem OK: %s", name)
        else:
            # Try without spaces/hyphens
            alt_name = name_clean.replace("-", "").replace(" ", "")
            smi = fetch_and_validate_smiles(alt_name)
            if smi:
                smiles_map[name] = smi
                log.info("  PubChem OK (alt): %s", name)
            else:
                missed.append(name)
                log.warning("  No SMILES found: %s", name)
        time.sleep(0.25)  # PubChem rate limit

    log.info("Mapped %d / %d antibiotics to SMILES (%d missed)",
             len(smiles_map), len(set(antibiotic_names)), len(missed))
    if missed:
        log.info("Missed antibiotics: %s", missed)
    return smiles_map


def build_project_tables(
    raw_df: pd.DataFrame,
    smiles_map: dict[str, str],
    output_dir: Path,
) -> None:
    """Transform BV-BRC data into project schema tables."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Filter to antibiotics with SMILES
    df = raw_df[raw_df["antibiotic"].isin(smiles_map)].copy()
    log.info("Records with SMILES: %d / %d", len(df), len(raw_df))

    # Filter to S/R only (drop Intermediate and unknowns)
    df = df[df["resistant_phenotype"].isin(["Susceptible", "Resistant"])].copy()
    df["label_bin"] = (df["resistant_phenotype"] == "Resistant").astype(int)
    log.info("After S/R filter: %d records", len(df))

    # Parse MIC
    df["mic"] = pd.to_numeric(df.get("measurement_value", pd.Series(dtype=float)),
                               errors="coerce")

    # --- drugs.csv ---
    drug_rows = []
    for name, smi in smiles_map.items():
        if name in df["antibiotic"].values:
            # Use normalized name for drug_id
            norm = normalize_drug_name(name) or name.lower().strip()
            drug_id = re.sub(r"[^a-z0-9]", "_", norm)
            drug_rows.append({"drug_id": drug_id, "drug_name": name, "smiles": smi})
    drugs_df = pd.DataFrame(drug_rows).drop_duplicates("drug_id")

    # Map antibiotic name -> drug_id
    name_to_id = {r["drug_name"]: r["drug_id"] for _, r in drugs_df.iterrows()}
    df["drug_id"] = df["antibiotic"].map(name_to_id)
    df = df.dropna(subset=["drug_id"])

    # --- isolates.csv ---
    isolates_df = (
        df[["genome_id", "genome_name"]]
        .drop_duplicates("genome_id")
        .rename(columns={"genome_id": "isolate_id"})
    )

    # Dynamic species assignment
    if "species_name" in df.columns:
        species_map = df.drop_duplicates("genome_id").set_index("genome_id")["species_name"]
        isolates_df["species"] = isolates_df["isolate_id"].map(species_map)
    else:
        # Fallback: parse from genome_name (first two words)
        isolates_df["species"] = isolates_df["genome_name"].str.extract(
            r'^(\w+\s+\w+)', expand=False
        ).fillna("Unknown")

    # --- pairs.csv ---
    pairs_df = df[["genome_id", "drug_id", "label_bin", "mic"]].rename(
        columns={"genome_id": "isolate_id"}
    )
    # Deduplicate: if same (isolate, drug) has multiple records, take majority vote
    dedup = pairs_df.groupby(["isolate_id", "drug_id"]).agg(
        label_bin=("label_bin", lambda x: int(x.mode().iloc[0])),
        mic=("mic", "median"),
    ).reset_index()

    # Save core tables
    drugs_df.to_csv(output_dir / "drugs.csv", index=False)
    isolates_df[["isolate_id", "species"]].to_csv(output_dir / "isolates.csv", index=False)
    dedup.to_csv(output_dir / "pairs.csv", index=False)

    log.info("Saved: %d drugs, %d isolates, %d pairs to %s",
             len(drugs_df), len(isolates_df), len(dedup), output_dir)

    # --- genome_features.csv ---
    genome_ids = list(isolates_df["isolate_id"].astype(str).unique())
    log.info("Downloading specialty genes for %d genomes...", len(genome_ids))
    batch_size = 200 if len(genome_ids) > 10000 else 100
    sp_gene_raw = download_specialty_genes(genome_ids, batch_size=batch_size)
    genome_features = build_genome_feature_matrix(sp_gene_raw, genome_ids)
    genome_features.to_csv(output_dir / "genome_features.csv", index=False)
    n_feat = len(genome_features.columns) - 1
    log.info("Saved genome_features.csv: %d isolates, %d features", len(genome_features), n_feat)

    # Print stats
    species_counts = isolates_df["species"].value_counts()
    print("\n" + "=" * 60)
    print("DATA DOWNLOAD SUMMARY")
    print("=" * 60)
    print(f"Species:    {len(species_counts)} species")
    for sp, cnt in species_counts.items():
        print(f"            {sp}: {cnt} isolates")
    print(f"Drugs:      {len(drugs_df)}")
    print(f"Isolates:   {len(isolates_df)}")
    print(f"Pairs:      {len(dedup)}")
    print(f"Genome features: {n_feat} genes")
    r_count = int(dedup["label_bin"].sum())
    s_count = len(dedup) - r_count
    print(f"Label dist: R={r_count} ({100*r_count/len(dedup):.1f}%) / S={s_count} ({100*s_count/len(dedup):.1f}%)")
    print(f"Output:     {output_dir}")
    print("=" * 60)
    print("\nDrugs:")
    for _, row in drugs_df.iterrows():
        n = len(dedup[dedup["drug_id"] == row["drug_id"]])
        print(f"  {row['drug_name']:30s}  (n={n:5d})")


def main():
    parser = argparse.ArgumentParser(description="Download BV-BRC AMR data")
    parser.add_argument("--output-dir", type=Path, default=Path("data/real/raw"))
    parser.add_argument(
        "--species-taxon", type=int, nargs="*", default=None,
        help="NCBI taxon ID(s). If omitted, downloads all 11 ESKAPE+ species.",
    )
    parser.add_argument("--max-records", type=int, default=500000,
                        help="Max records per species (default: 500000)")
    parser.add_argument("--single-species", action="store_true",
                        help="Legacy mode: download only E. coli (taxon_id=562)")
    args = parser.parse_args()

    # Determine which species to download
    if args.single_species:
        species_dict = {562: "Escherichia coli"}
    elif args.species_taxon:
        species_dict = {tid: ESKAPE_SPECIES.get(tid, f"taxon_{tid}")
                        for tid in args.species_taxon}
    else:
        species_dict = ESKAPE_SPECIES.copy()

    log.info("Downloading BV-BRC AMR data for %d species ...", len(species_dict))
    for tid, name in species_dict.items():
        log.info("  %d: %s", tid, name)

    # Download all species
    raw_df = download_multi_species(species_dict, args.max_records)

    if raw_df.empty:
        log.error("No data downloaded!")
        return

    # Normalize drug names
    raw_df["antibiotic_original"] = raw_df["antibiotic"]
    normalized = raw_df["antibiotic_original"].apply(normalize_drug_name)

    # Drop rows where normalization returned None (non-drug entries)
    n_before = len(raw_df)
    mask = normalized.notna()
    raw_df = raw_df[mask].copy()
    raw_df["antibiotic"] = normalized[mask].values
    n_dropped = n_before - len(raw_df)
    if n_dropped > 0:
        log.info("Dropped %d records with non-drug antibiotic entries", n_dropped)

    antibiotic_names = raw_df["antibiotic"].dropna().unique().tolist()
    log.info("Found %d unique antibiotics (after normalization)", len(antibiotic_names))

    log.info("Mapping antibiotics to SMILES ...")
    smiles_map = map_antibiotics_to_smiles(antibiotic_names)

    build_project_tables(raw_df, smiles_map, args.output_dir)


if __name__ == "__main__":
    main()
