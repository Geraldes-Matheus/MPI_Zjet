# -*- coding: utf-8 -*-
import FWCore.ParameterSet.Config as cms

process = cms.Process("GEN")

# Input HepMC2
process.source = cms.Source(
    "MCFileSource",
    fileNames = cms.untracked.vstring("file:input_stream.hepmc"),
    firstRun = cms.untracked.uint32(1),
    firstLuminosityBlockForEachRun = cms.untracked.VLuminosityBlockID(
        cms.untracked.LuminosityBlockID(1,1)
    ),
    firstEvent = cms.untracked.uint32(1)
)

process.maxEvents = cms.untracked.PSet(
    input = cms.untracked.int32(-1)
)

# Services
process.load("Configuration.StandardSequences.Services_cff")
process.load("FWCore.MessageService.MessageLogger_cfi")
process.MessageLogger.cerr.FwkReport.reportEvery = 1000

# Particle table
process.load("SimGeneral.HepPDTESSource.pythiapdt_cfi")

process.RandomNumberGeneratorService = cms.Service(
    "RandomNumberGeneratorService",
    generatorSmeared = cms.PSet(
        initialSeed = cms.untracked.uint32(12345),
        engineName = cms.untracked.string("HepJamesRandom")
    )
)

# Vertex smearing 2017
process.load(
    "IOMC.EventVertexGenerators.VtxSmearedRealistic25ns13TeVEarly2017Collision_cfi"
)

# Cria o label esperado pelo SIM
process.generatorSmeared = process.VtxSmeared.clone(
    src = cms.InputTag("source","generator")
)

# GenParticles - le do HepMC JA smeared, nao do source bruto
process.load("PhysicsTools.HepMCCandAlgos.genParticles_cfi")
process.genParticles.src = cms.InputTag("generatorSmeared")

# Output
process.out = cms.OutputModule(
    "PoolOutputModule",
    fileName = cms.untracked.string("step0_GEN.root"),
    outputCommands = cms.untracked.vstring("keep *")
)

process.p = cms.Path(
    process.generatorSmeared *
    process.genParticles
)

process.end = cms.EndPath(process.out)