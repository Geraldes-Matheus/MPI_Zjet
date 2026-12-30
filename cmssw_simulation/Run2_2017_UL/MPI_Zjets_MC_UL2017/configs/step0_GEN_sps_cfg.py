# -*- coding: utf-8 -*-
"""Configuracao deterministica de step0 GEN para SPS (MPI-OFF) com HepMC2GenInfo."""

import json
import os
import FWCore.ParameterSet.Config as cms
from FWCore.ParameterSet.VarParsing import VarParsing

options = VarParsing()
options.register(
    "jobId",
    int(os.environ.get("CMSSW_JOB_ID", "0")),
    VarParsing.multiplicity.singleton,
    VarParsing.varType.int,
    "ID numerico do job para derivacao deterministica da seed e lumi block",
)
options.register(
    "baseSeed",
    23456,
    VarParsing.multiplicity.singleton,
    VarParsing.varType.int,
    "Seed base para calculo deterministico",
)
options.register(
    "inputFile",
    "file:input_stream.hepmc",
    VarParsing.multiplicity.singleton,
    VarParsing.varType.string,
    "Arquivo HepMC2 de entrada",
)
options.register(
    "outputFile",
    "step0_GEN.root",
    VarParsing.multiplicity.singleton,
    VarParsing.varType.string,
    "Arquivo ROOT de saida",
)
options.register(
    "maxEvents",
    -1,
    VarParsing.multiplicity.singleton,
    VarParsing.varType.int,
    "Numero maximo de eventos (-1 = todos)",
)
options.register(
    "seedMetaOut",
    "",
    VarParsing.multiplicity.singleton,
    VarParsing.varType.string,
    "Caminho opcional para JSON com metadados da seed",
)
options.parseArguments()

initial_seed = (int(options.baseSeed) + 10007 * int(options.jobId)) % 900000000 + 1
lumi_id = int(options.jobId) + 1
meta_path = options.seedMetaOut or ("seed_metadata_step0_job%d.json" % int(options.jobId))
with open(meta_path, "w") as mf:
    json.dump(
        {
            "job_id": int(options.jobId),
            "lumi_id": int(lumi_id),
            "base_seed": int(options.baseSeed),
            "initial_seed": int(initial_seed),
            "max_events": int(options.maxEvents),
            "configuration": "step0_GEN_sps_cfg.py",
            "engine": "HepJamesRandom",
            "modules": ["generator", "generatorSmeared"],
        },
        mf,
        indent=2,
    )

process = cms.Process("GEN")

process.source = cms.Source(
    "MCFileSource",
    fileNames=cms.untracked.vstring(options.inputFile),
    firstRun=cms.untracked.uint32(1),
    firstLuminosityBlockForEachRun=cms.untracked.VLuminosityBlockID(
        cms.untracked.LuminosityBlockID(1, lumi_id)
    ),
    firstEvent=cms.untracked.uint32(1),
)

process.maxEvents = cms.untracked.PSet(input=cms.untracked.int32(int(options.maxEvents)))

process.load("Configuration.StandardSequences.Services_cff")
process.load("FWCore.MessageService.MessageLogger_cfi")
process.MessageLogger.cerr.FwkReport.reportEvery = 1000
process.load("SimGeneral.HepPDTESSource.pythiapdt_cfi")

process.RandomNumberGeneratorService = cms.Service(
    "RandomNumberGeneratorService",
    generatorSmeared=cms.PSet(
        initialSeed=cms.untracked.uint32(initial_seed),
        engineName=cms.untracked.string("HepJamesRandom"),
    ),
)

process.generator = cms.EDProducer(
    "HepMC2GenInfo",
    src=cms.InputTag("source", "generator"),
)

process.load("IOMC.EventVertexGenerators.VtxSmearedRealistic25ns13TeVEarly2017Collision_cfi")
process.generatorSmeared = process.VtxSmeared.clone(
    src=cms.InputTag("source", "generator")
)

process.load("PhysicsTools.HepMCCandAlgos.genParticles_cfi")
process.genParticles.src = cms.InputTag("generatorSmeared")

process.out = cms.OutputModule(
    "PoolOutputModule",
    fileName=cms.untracked.string(options.outputFile),
    outputCommands=cms.untracked.vstring("keep *"),
)

process.p = cms.Path(process.generator * process.generatorSmeared * process.genParticles)
process.end = cms.EndPath(process.out)
