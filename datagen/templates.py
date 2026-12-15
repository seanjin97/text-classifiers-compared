"""Hand-written template families for the programmatic generator.

Each family is one string; surface variants are separated by " || ".
Placeholders: {L} location (at most once per variant), {n} small count,
{t} a time word, {m} minutes.  A variant without {L} yields location=None.
"""

PICKED_UP = [
    "PO liao {L} || PO done || po done lah {L}",
    "collected {n}pcs frm {L} || collected parcel already || {n} pcs collected {L}",
    "{L} pick up done || pick up done || pickup done {L} {n}pcs",
    "拿了 at {L} || 拿了 parcel || 拿了{n}个 {L}",
    "driver say PO done {L} || driver say PO liao || ah seng say PO done at {L}",
    "PU done {L} || PU liao || PU {n}pcs {L} done",
    "got the parcel frm {L} liao || got the parcel liao || already got parcel from sender {L}",
    "picked up {n} parcel at {L} || picked up {n} pcs || picked up at {L} just now",
    "PO complete {L} || PO completed || PO complete {n}pcs {L} ok",
    "P.O. done {L} || P.O. liao || P.O. done at {L} {n}pcs",
    "already collect from {L} || already collect {n} pcs || collect liao at {L}",
    "sender hand me the parcels {L} || sender gave me {n} box {L} || merchant pass me the parcel at {L}",
    "reached {L}, PO done || arrive {L} PO liao || reach {L} already PO",
    "loaded {n} pcs frm {L} || loaded parcels into van from {L} || load up at {L} done",
    "PO ok {L} || PO ok lah || PO ok all {n} pcs {L}",
    "pickup scan done {L} || pickup scanned {n}pcs || scan PU done {L}",
    "dah collect {L} || dah collect liao || sudah collect {n}pcs {L}",
    "PO at {L} done, {n}pcs || PO {n}pcs done || PO'd {n} pcs at {L}",
    "took the {n} parcels from {L} || took parcels from sender || took {n}pcs frm {L} counter",
    "collected already boss {L} || collected already boss || boss PO done {L}",
    "supervisor say PO done {L} || hub say PO done || dispatcher told me PO done at {L}",
    "PO finish {L} || PO finish already || PO finish {n}pcs {L}",
    "[PO] {L} done || [PO] done || [PO] {n}pcs done {L}",
    "pick up from {L} done {n}pcs || pick up from sender done || done pick up at {L}",
    "dah PO {L} || dah PO lor || dah PO {n}pcs at {L}",
    "retrieved {n}pcs {L} locker || retrieved parcel from locker {L} || retrieved from {L}",
]

DROPPED_OFF = [
    "DO {L} done || DO done || DO done lah {n}pcs {L}",
    "DP liao {L} || DP liao || DP done {L}",
    "已送到 {L} || 已送到 || 已送到{n}个 at {L}",
    "left at door {L} || left at door || left {n}pcs at the door {L}",
    "pass to guardhouse {L} || passed to guard || pass to guardhouse already",
    "delivered {n}pcs to {L} || delivered liao || delivered at {L} just now",
    "delivred {L} || delivred ok || delivred {n} parcel {L}",
    "handed to cust {L} || handed to cust already || hand to customer {n}pcs {L}",
    "put in locker {L} || put in locker liao || dropped into locker at {L}",
    "D.O. done {L} || D.O. liao || D.O. complete {n}pcs {L}",
    "DO liao {L} sia || DO liao sia || DO liao lor {L}",
    "parcel received by cust {L} || cust received already || cust took parcel from me at {L}",
    "driver say DO liao {L} || driver say DO done || ah kow say DO liao at {L}",
    "POD done {L} || POD signed already || POD taken {n}pcs {L}",
    "left with guard at {L} || left with security || left with neighbour {L}",
    "dropped {n}pcs at {L} || dropped off parcel || dropped at the lobby {L}",
    "DO complete {L} || DO complete {n}pcs || DO completed all {L}",
    "put in letterbox {L} || put in mailbox already || delivered to mailbox {L}",
    "送到了 {L} || 送到了 || 送到了{n}个 {L}",
    "sudah DO {L} || dah DO lor || dah DO {n}pcs at {L}",
    "DO ok {L} || DO ok boss || DO ok {n} pcs {L}",
    "all {n} parcel delivered {L} || all delivered liao || all done DO {L}",
    "gave the parcel to wife at {L} || gave parcel to uncle at {L} || gave to the auntie {L}",
    "DO finish {L} || DO finish already || DO finish {n}pcs {L}",
    "pass to cust at {L} done || pass to cust done || pass cust at {L} liao",
    "parcel signed by cust {L} || signed by cust already || cust signed for {n}pcs at {L}",
]

NOT_PICKED_UP_NO_SHOW = [
    "reach {L} liao bo lang, cannot PO || reach liao bo lang cannot PO || reached {L} bo lang, PO fail",
    "shop close at {L}, no show || shop closed, no show || shop close {L} no show",
    "call {n} times no answer at {L}, PO fail || call {n} times no answer, PO fail || called {n}x sender no answer PO fail {L}",
    "no one at pickup point {L} || nobody at pickup, cannot PO || nobody at {L} pickup cannot collect",
    "sender no show {L} || sender no show lah || sender no show at {L} wait {m} min liao",
    "arrived {L} but shop not open, cannot PO || shop not open cannot PO || reach but shop not open cannot collect {L}",
    "reach {L} 没人 cannot PO || 没人 at pickup cannot PO || 到了 {L} 没人, cannot PO",
    "parcel not ready at {L}, cannot PO || parcel not ready cannot collect || merchant say parcel not ready {L}, PO fail",
    "PO fail {L} sender not around || PO fail sender not around || PO failed at {L} no one",
    "went to {L} to PO, shop shut || went pickup shop shut || shop shut at {L} cannot PO",
    "bo lang at pickup {L} || bo lang at pickup || bo lang at {L} pickup sia",
    "reach {L} sender phone off, cannot PO || reached already sender cant be reached cannot PO || sender not reachable, reach {L} cannot PO",
    "wait {m} min at {L} nobody come, PO fail || wait {m} min nobody come PO fail || waited {m}min {L} no one, give up PO",
    "door locked at {L}, cannot PO || door locked cannot PO || office locked {L} cannot PO",
    "sender no show for pickup {L} || pickup no show || no show for pickup at {L}",
    "PO unsuccessful {L} shop closed || PO unsuccessful, shop closed || PO unsuccessful at {L} nobody",
    "tak ada orang at {L}, cannot PO || tak ada orang, cannot PO || sampai {L} tak ada orang cannot PO",
    "sender dont reply, reach {L} cannot PO || sender dun reply cannot PO || sender dun reply at {L} PO fail",
    "tried PO at {L} but shop closed || shop not open, tried PO already || shop not open yet at {L}, tried PO",
    "no one answer door {L} cannot PO || no one answer door, cannot PO || ring bell no one answer {L} cannot PO",
    "merchant closed today {L}, cannot PO || merchant closed today cannot PO || reach {L} merchant closed today",
    "PU fail {L} no show || PU fail no show || PU fail at {L} bo lang",
    "shop close liao {L} sian, cannot PO || shop close liao sian cannot PO || reach {L} shop close liao sian",
    "driver say no one at {L} cannot PO || driver say shop close cannot PO || driver say sender no show at {L}",
    "pickup attempt failed {L} no one || pickup attempt failed, no one || attempted pickup {L} shop closed",
    "到了 {L} but 没人 cannot PO || 没人 cannot PO || 去了 {L} shop 关门 no show",
]

MISSING_NOT_FOUND = [
    "1 parcel tak jumpa in van || {n} parcel tak jumpa in van || parcel tak jumpa in van lor",
    "cannot find the box at {L} || cannot find the box || cannot find box at {L} anywhere",
    "找不到 parcel at {L} || 找不到 parcel || 找不到{n}个 parcel {L}",
    "cust say never receive {L} || cust say never receive || cust say never receive parcel at {L}",
    "parcel missing at {L} || parcel missing || {n} parcel missing from van",
    "lost {n} parcel {L} || lost 1 parcel || lost one parcel at {L} hub",
    "cannot find parcel in van || cannot find parcel in van liao || cant find the parcel in van, searched {L}",
    "parcel not found at {L} hub || parcel not found at hub || {n}pcs not found {L}",
    "scan list got but parcel tak jumpa {L} || got on list but tak jumpa || list got {n} but tak jumpa at {L}",
    "parcel hilang at {L} || parcel hilang || {n} parcel hilang in van",
    "cust claim never receive parcel {L} || cust claim never receive || cust claim parcel not received at {L}",
    "cannot trace the parcel {L} || cannot trace parcel || cannot trace {n} parcel at {L}",
    "checked whole van no parcel {L} || checked whole van, no parcel || checked whole van still cannot find {L}",
    "parcel gone {L} sia || parcel gone sia || parcel gone from shelf at {L}",
    "missing {n}pcs at {L} || missing {n} pcs || missing parcel at {L} after sorting",
    "cari everywhere tak jumpa {L} || cari everywhere tak jumpa || cari {n} parcel tak jumpa",
    "driver say parcel missing {L} || driver say cannot find parcel || ah huat say lost parcel at {L}",
    "没找到 parcel {L} || 没找到 parcel || 找不到 box in van",
    "box vanish from van at {L} || box vanish || box vanished {L}",
    "cannot find the parcel at pickup point {L} || can't find parcel at pickup || can't find the pkg at {L} counter",
    "recipient never receive {L} || recipient never receive || recipient say never receive {n} pcs at {L}",
    "parcel not in van, checked {L} || parcel not in van || {n} parcel not in van",
    "short {n}pcs at {L} || short {n} parcel || short 1 parcel after loading {L}",
    "cant locate parcel {L} || cant locate parcel in van || cant locate {n} pcs at {L}",
    "customer say parcel never arrive {L} || customer say parcel never arrive || customer say not received {L}",
    "walao parcel tak jumpa {L} || walao cannot find parcel || walao {n} parcel cannot find at {L}",
]

RETURNED_CANCELLED = [
    "RTS liao || RTS liao {L} || RTS done {L}",
    "cust cancel, bring back to {L} || cust cancel bring back hub || cust cancel, bring back hub done",
    "退回 sender done || 退回 sender {L} || 退回 {L} 了",
    "job cancel by merchant || job cancel by merchant {L} || job cancelled by merchant {n}pcs {L}",
    "returned to sender {L} || returned to sender || returned {n} pcs to sender at {L}",
    "RTS done {n}pcs {L} || RTS done || RTS completed {L}",
    "order cancelled by cust {L} || order cancelled by cust || order cancelled {L}",
    "cust cancel liao || cust cancel liao {L} || cust cancel liao lor {L}",
    "brought back to hub {L} || brought back to hub || bring back hub done {L}",
    "return to sender done {L} || return to sender done || return to sender {n}pcs done {L}",
    "已取消 {L} || 已取消 || 取消了 {L}",
    "RTS-ed {n}pcs {L} || RTS-ed || RTS'd at {L}",
    "driver say RTS liao {L} || driver say RTS done || ah beng say RTS already at {L}",
    "sender cancel the job {L} || sender cancel the job || sender cancelled job at {L}",
    "send back to merchant {L} done || send back to merchant liao || sent back to merchant at {L}",
    "cust refuse, RTS done {L} || cust refuse parcel so RTS done || cust refuse to accept, RTS-ed at {L}",
    "parcel return hub {L} already || return hub already || parcel returned hub {L}",
    "cancel liao {L} || cancel liao || job cancel liao {L} sia",
    "RTS submitted {L} || RTS submitted || RTS submitted {n}pcs {L}",
    "merchant cancel order {L}, back to hub || merchant cancel order || merchant cancel order, parcel back to hub {L}",
    "退回 hub {L} liao || 退回 hub liao || 已退回 {L}",
    "order cancel by sender, bring back {L} || order cancel by sender || order cancel by sender lah {L}",
    "returned parcel to hub counter {L} || returned to hub counter || returned parcels at {L} counter",
    "RTS completed, {n}pcs back at {L} || RTS completed {n}pcs || RTS completed back at {L}",
    "cust cancel order already {L} || cust cancel order already || cust cancel order liao at {L}",
    "dispatcher say job cancel {L} || dispatcher say job cancel || boss say job cancelled at {L}",
]

# Each combo clause reports PICKED_UP then DROPPED_OFF at the same location.
COMBO = [
    "PO and DO at {L} || PO n DO {L} done",
    "collected & delivered {L} || collected then delivered at {L}",
    "PO liao DO liao {L} || PO + DO done {L}",
    "PU n DO done at {L} || PU, DO all done {L}",
]

REQUEST = [
    "pls PO at {L} {t} || pls PO {L} before {t} || please PO at {L} asap",
    "can help DO {L}? || can help DO blk {n}? || help me DO {L} pls",
    "pls DO {L} by {t} || pls DO by {t} || please DO {n}pcs {L}",
    "need RTS the {n} parcel || pls RTS {L} || need to RTS all {n}pcs {L} today",
    "pls collect {n}pcs from {L} || pls collect from {L} {t} || please collect parcel at {L} later",
    "can you check the parcel at {L}? || pls check van for {n} parcel || pls help search for the box {L}",
    "pls cancel the job {L} || can cancel job {L}? || pls cancel order {n}",
    "pls leave at door {L} || pls leave at guardhouse {L} || can leave at door or not {L}?",
]

PLAN = [
    "will DO later {L} || will DO {L} {t} || will DO tmr",
    "otw to PO {L} || otw PO || otw to {L} PO now",
    "reaching {L} in {m} min || reaching in {m} min || reach {L} in {m}min",
    "going to RTS tmr || later RTS {L} || will RTS {n}pcs {L} {t}",
    "otw DO {L} || otw DO now || otw DO {n}pcs {L}",
    "later PO at {L} {t} || later PO || later PO {L} then DO",
    "gonna cancel the job {L} later || gonna cancel later || will cancel order {L} tmr",
    "will go search for the parcel at {L} later || will search van later || later go look for parcel {L}",
]

QUESTION = [
    "DO already? || DO {L} already? || DO {n}pcs {L} already ah?",
    "got PO the parcel or not? || got PO or not {L}? || PO liao or not?",
    "RTS liao meh? || RTS done {L}? || RTS already ah?",
    "{L} parcel found already? || parcel found already meh? || found the box at {L} yet?",
    "who PO at {L}? || who go PO {L}? || anyone PO {L}?",
    "cust cancel ah? || cust cancel liao? || job cancel already {L}?",
    "delivered to {L} already? || delivered liao? || has the parcel been delivered {L}?",
    "shop open or not {L}? || sender there at {L}? || got ppl at {L} for PO?",
]

CONDITIONAL = [
    "if no one then RTS || if no one at {L} then RTS || if no one home RTS the {n}pcs",
    "later if cannot find call me || if cannot find the parcel tell me || if cannot find at {L} call hub",
    "if cannot PO tell me || if cannot PO at {L} then go back || if cannot PO {L} just wait",
    "if cust not in leave at guardhouse {L} || if cust not in leave at door || if nobody home leave with guard {L}",
    "if cust cancel then RTS || if cancel bring back {L} || if cust cancel, RTS lor",
    "if got time PO {L} || if got time PO later || if got time PO {n}pcs at {L} on the way",
    "if parcel missing report to hub || if parcel tak jumpa tell boss || if lost parcel call hub {L}",
    "if shop close then no show lor || if shop close, wait {m} min || if shop close at {L} just go back",
]

NEGATION = [
    "haven't PO yet || haven't PO {L} yet || haven't PO {n}pcs yet",
    "not yet DO {L} || not yet DO || not yet DO lah {n}pcs",
    "never RTS yet || haven't RTS yet || not yet RTS {L}",
    "haven't collect {L} yet || not yet collect || haven't collect the {n} pcs yet",
    "not delivered yet {L} || not delivered yet || delivery not done yet {n}pcs",
    "job not cancelled yet || not cancel yet {L} || order not cancelled yet",
    "parcel not lost lah || not lost, still in van || not missing, still in van {L}",
    "not PO yet leh {L} || PO not yet || PO not done yet {L}",
]

FAILED_DELIVERY = [
    "DO fail cust not home {L} || DO fail cust not home || DO failed cust not home {n}pcs {L}",
    "no one at unit, will redeliver || no one at unit {L} will redeliver || no one at unit {L} so redeliver tmr",
    "cust not in, DO fail {L} || cust not in || cust not in at {L} cannot DO",
    "nobody home {L}, cannot DO || nobody home cannot DO || nobody home at {L} DO fail",
    "DO attempt {n} failed no ppl home {L} || DO attempt failed || DO attempt {n} fail {L}",
    "knock {n} times no answer {L}, DO fail || ring bell no answer cannot DO || ring bell no answer {L}, cust not home",
    "cust no answer call, DO fail {L} || cust dun pick up call, cannot DO || cust phone off cannot DO {L}",
    "没人 at {L} cannot DO || 没人在家 DO fail || 没人 DO fail {L}",
]

HABITUAL = [
    "usually DO before {t} || usually DO before 5 || usually DO {L} before {t}",
    "always PO at {L} in the morning || always PO morning || always PO {L} first",
    "normally RTS take {n} days || normally RTS take 3 days || RTS usually take {n} days",
    "{L} always no parking, DO must park far || always cannot find parking {L} || always jam at {L}",
    "cust always cancel last min || cust always cancel last minute {L} || merchants always cancel last min",
    "parcels always tak jumpa at {L} on Mondays || parcel always tak jumpa on peak days || parcels always go missing during 11.11",
    "every day PO at {L} {t} || every day PO {t} || daily PO {L} around {t}",
    "usually leave at door {L} || usually DO guardhouse for {L} || normally leave at door for {L}",
]

CHITCHAT = [
    "ok noted || ok noted lah || noted boss",
    "jam like siao on PIE || jam like siao on CTE || jam like siao at {L}",
    "makan first || makan first lah || go makan first {m} min",
    "lunch where || lunch where today || lunch at {L}?",
    "so tired sia || so tired today || so tired already",
    "weather damn hot || weather damn hot today || rain so heavy sia",
    "app hang again || app hang again sia || scanner hang again {L}",
    "salary when come ah || salary come already? || when salary come",
    "toilet break {m}min || toilet break first || toilet break at {L}",
    "ok thanks bro || thanks boss || tq bro",
    "wait ah || wait a bit || wait {m} min ya",
    "van tyre flat sia || van tyre flat || van tyre flat at {L}",
    "parking so hard at {L} || parking damn hard || no parking again",
    "tmr off day ah || tmr ph || tmr need work?",
    "petrol price up again || petrol up again sian || petrol jialat expensive",
    "ok can || can can || ok lor",
    "好的 || 好的 boss || 收到 boss",
    "hello anyone online || hello || boss online?",
]

EVENT_CATS = {
    "PICKED_UP": ("pu", PICKED_UP),
    "DROPPED_OFF": ("do", DROPPED_OFF),
    "NOT_PICKED_UP_NO_SHOW": ("ns", NOT_PICKED_UP_NO_SHOW),
    "MISSING_NOT_FOUND": ("ms", MISSING_NOT_FOUND),
    "RETURNED_CANCELLED": ("rc", RETURNED_CANCELLED),
}
COMBO_CAT = ("cb", COMBO)
DECOY_CATS = {
    "request_decoy": ("rq", REQUEST),
    "plan_decoy": ("pl", PLAN),
    "question_decoy": ("qn", QUESTION),
    "conditional_decoy": ("cd", CONDITIONAL),
    "negation_decoy": ("ng", NEGATION),
    "failed_delivery_decoy": ("fd", FAILED_DELIVERY),
    "habitual_decoy": ("hb", HABITUAL),
}
CHITCHAT_CAT = ("cc", CHITCHAT)
