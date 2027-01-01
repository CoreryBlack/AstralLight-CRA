// Local smoke test of the generated, single-file report. No app control or URL loading.
import AppKit
import WebKit
import Foundation

let input = URL(fileURLWithPath: CommandLine.arguments[1]).standardizedFileURL
let maxWidth=CGFloat(Double(CommandLine.arguments[2])!)
let maxHeight:CGFloat=1000
let target=CommandLine.arguments.count==4 ? URL(fileURLWithPath:CommandLine.arguments[3]) : nil
let focusTrial = target?.lastPathComponent.contains("branch") ?? false
let js = #"""
(() => {
 let checks=0,proofs=0,entries=0;
 const check=v=>{if(!v)throw Error("check "+checks+" seed="+person+" "+value('task')+" "+value('mode')+" "+value('context')+" "+value('peer')); checks++};
 const select=(name,v)=>{$(name).value=v;$(name).onchange();check(value(name)===v)};
 const none=/NaN|undefined|Infinity|\[object Object\]|null/;
 const visual=()=>{
   check(!none.test(document.body.innerText));
   check($('people').children.length===cases.length);
   check(document.querySelectorAll('#bars [aria-pressed=true]').length===1);
   check(document.querySelectorAll('#people [aria-pressed=true]').length===1);
   check($('proofs').children.length===2);
   check(document.documentElement.scrollWidth<=window.innerWidth+2);
   check($('kpi').children.length===4);
 };
 for(const batch of batches) {
    select('batch',batch);
    for(const task of ['math','switch','late']){
     select('task',task);
     for(const mode of ['K','F','flip']){
       select('mode',mode);
       check($('stageLabel').hidden===(mode!=='flip'));
       for(const opt of Array.from($('peer').options)){
        select('peer',opt.value);
        for (const step of (mode==='flip'?['0','8','88','232','376']:['0'])){
          if(mode==='flip')select('stage',step);
          for(const ctx of Object.keys(contexts[task])){
            select('context',ctx);
            for(const dom of ['all','held']){
              select('domain',dom);
              for (const r of cases){
                check(r.t===task && selected(r));
                for(let j=0;j<7;j++){
                  const m=measure(r,j);
                  check(m.n>0n && m.counts.every(k=>k>=0n) && m.counts.reduce((x,y)=>x+y)===m.n)
                }
                const ex=axis(r)[5];
                if(ex.gain){check(ex.gain[2]===ex.gain[3] && ex.gain[2]!==ex.gain[4]);proofs++}
                if(ex.loss){check(ex.loss[2]!==ex.loss[3] && ex.loss[2]===ex.loss[4]);proofs++}
                entries++;
              }
              if(!($('jump').disabled)){$('jump').click();check(relation(cases[person])!=='same')}
            }
          }
        }
       }
       for(let i=0;i<people.length;i++){
        $('people').children[i].click();
        check($('person').textContent.includes(people[i].seed));
        $('bars').children[1+i%7].click();
        check(width===i%7);
        visual();
       }
     }
    }
 }
 check(entries===archive.people.length*480);
 if(batches.includes('replica')){
  $('example').click();
  check(people[person].seed==='600969726');
  check(textMatch($('trade'),'9','17'));
  check(relation(cases[person])==='mixed');
  visual();
 }
 function textMatch(a,b,c){return a.innerText.includes(b)&&a.innerText.includes(c)}
 if(!\#(focusTrial ? "true" : "false")){
  select('batch',batches[0]);select('task','math');select('mode','K');select('peer',peerMethods[4]);select('domain','all');
  choose(0);$('bars').children[7].click();
 }
 visual();
 return JSON.stringify({checks,entries,proofs,viewport:window.innerWidth,width:document.documentElement.scrollWidth});
})()
"""#
@MainActor
final class LocalRun: NSObject,WKNavigationDelegate {
    var view:WKWebView!
    func run(){
        precondition(input.isFileURL && input.lastPathComponent=="sets.html")
        view=WKWebView(frame:NSRect(x:0,y:0,width:maxWidth,height:maxHeight))
        view.navigationDelegate=self
        view.loadHTMLString(try! String(contentsOf:input,encoding:.utf8), baseURL:nil)
    }
    func webView(_ webView:WKWebView,didFinish navigation:WKNavigation!){
        webView.evaluateJavaScript(js){data,err in
            if let err=err {print(err);exit(2)}
            print(data ?? "missing")
            if let file=target{
                let config=WKSnapshotConfiguration()
                if focusTrial {
                    webView.evaluateJavaScript("document.getElementById('cohort').scrollIntoView()"){_,err in
                        if let err=err {print(err);exit(6)}
                        DispatchQueue.main.asyncAfter(deadline:.now()+0.2) {self.snapshot(file,webView,config)}
                    }
                }else{self.snapshot(file,webView,config)}
            }else {exit(0)}
        }
    }
    func snapshot(_ file:URL,_ webView:WKWebView,_ config:WKSnapshotConfiguration){
                config.snapshotWidth=NSNumber(value:Double(maxWidth)/2.0)
                webView.takeSnapshot(with:config){img,err in
                    if let err=err {print(err);exit(3)}
                    let data=NSBitmapImageRep(data:img!.tiffRepresentation!)!.representation(using:.png,properties:[:])!
                    try! data.write(to:file,options:.withoutOverwriting)
                    exit(0)
                }
    }
}
let app=NSApplication.shared
app.setActivationPolicy(.prohibited)
let local=LocalRun()
DispatchQueue.main.async{ local.run() }
DispatchQueue.main.asyncAfter(deadline:.now()+85){print("render timed out");exit(4)}
app.run()
