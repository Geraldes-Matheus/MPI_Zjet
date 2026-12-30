#include <memory>

#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/Frameworkfwd.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/Run.h"
#include "FWCore/Framework/interface/one/EDProducer.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "SimDataFormats/GeneratorProducts/interface/GenEventInfoProduct.h"
#include "SimDataFormats/GeneratorProducts/interface/GenRunInfoProduct.h"
#include "SimDataFormats/GeneratorProducts/interface/HepMCProduct.h"

class HepMC2GenInfo : public edm::one::EDProducer<edm::BeginRunProducer> {
public:
  explicit HepMC2GenInfo(const edm::ParameterSet& iConfig)
      : srcToken_(consumes<edm::HepMCProduct>(iConfig.getParameter<edm::InputTag>("src"))) {
    produces<GenEventInfoProduct>();
    produces<GenRunInfoProduct, edm::Transition::BeginRun>();
  }

  ~HepMC2GenInfo() override = default;

  void beginRunProduce(edm::Run& iRun, const edm::EventSetup&) override {
    auto runInfo = std::make_unique<GenRunInfoProduct>();
    runInfo->setInternalXSec(GenRunInfoProduct::XSec(1.0, 0.0));
    iRun.put(std::move(runInfo));
  }

  void produce(edm::Event& iEvent, const edm::EventSetup&) override {
    edm::Handle<edm::HepMCProduct> hepmcHandle;
    iEvent.getByToken(srcToken_, hepmcHandle);

    const HepMC::GenEvent* evt = hepmcHandle.isValid() ? hepmcHandle->GetEvent() : nullptr;
    if (evt != nullptr && !evt->weights().empty()) {
      iEvent.put(std::make_unique<GenEventInfoProduct>(evt));
    } else {
      iEvent.put(std::make_unique<GenEventInfoProduct>());
    }
  }

private:
  edm::EDGetTokenT<edm::HepMCProduct> srcToken_;
};

DEFINE_FWK_MODULE(HepMC2GenInfo);
