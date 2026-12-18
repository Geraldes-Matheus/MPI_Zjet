# -*- mode: conf -*-
# MyZJetsAnalysis.plot

# BEGIN PLOT /MyZJetsAnalysis/inc_multiplicity
Title=Jet multiplicity
XLabel=Multiplicity N
YLabel=1/N dN/dN
LogY=1
END PLOT


# BEGIN PLOT /MyZJetsAnalysis/inc_delta_pt_rel
Title=$\Delta p_T^{\rm rel}(j1,j2)$
XLabel=$\Delta p_T^{\rm rel}$
YLabel=1/N dN/d($\Delta p_T^{\rm rel}$)
LogY=1
END PLOT


# BEGIN PLOT /MyZJetsAnalysis/inc_delta_S
Title=$\Delta S(Z,\mathrm{dijet})$
XLabel=$\Delta S$ [rad]
YLabel=1/N dN/d($\Delta S$)
LogY=1
END PLOT


# BEGIN PLOT /MyZJetsAnalysis/enh_multiplicity
Title=Jet multiplicity, $p_T(Z)<10$ GeV
XLabel=Multiplicity N
YLabel=1/N dN/dN
LogY=1
END PLOT


# BEGIN PLOT /MyZJetsAnalysis/enh_delta_pt_rel
Title=$\Delta p_T^{\rm rel}(j1,j2)$, $p_T(Z)<10$ GeV
XLabel=$\Delta p_T^{\rm rel}$
YLabel=1/N dN/d($\Delta p_T^{\rm rel}$)
LogY=1
END PLOT


#  BEGIN PLOT /MyZJetsAnalysis/enh_delta_S
Title=$\Delta S(Z,\mathrm{dijet})$, $p_T(Z)<10$ GeV
XLabel=$\Delta S$ [rad]
YLabel=1/N dN/d($\Delta S$)
LogY=1
END PLOT