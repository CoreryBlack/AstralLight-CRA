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
 let checks=0;
 const check=v=>{if(!v)throw Error("inconsistent check "+checks);checks++};
 const choose=(id,k)=>{let x=document.getElementById(id); x.value=k; x.onchange()};
 const matrix=()=>document.querySelectorAll('#matrix tbody tr');
 const verify=()=>{
  check(document.querySelectorAll('#branch polyline').length===2);
  check(document.querySelectorAll('#stepHits span').length===15);
  check(document.querySelectorAll('#branchButtons button[aria-pressed=true]').length===1);
  check(!document.getElementById('branch').innerHTML.includes("NaN"));
  check(document.querySelectorAll('#path tbody tr').length===4);
  check(document.querySelectorAll('#vote tbody tr').length===4);
  check(document.querySelectorAll('#test tbody tr').length>0);
  check(document.querySelectorAll('#final tbody tr').length===7);
  check(matrix().length===document.querySelectorAll('#plot polyline').length);
  check(!/NaN|undefined|\[object Object\]|null/.test(document.body.innerText));
  check(!document.getElementById("plot").innerHTML.includes("NaN"));
  check(document.documentElement.scrollWidth<=window.innerWidth+2);
 };
 verify();
 for(let [id,part] of Object.entries(archive.data)){
  choose('batch',id);
  for(let b of ['K','F']) for(let t of ['math','switch','late']){
    choose('budget',b); choose('task',t);
    let fields=Object.keys(part.curves[b+'-'+t]);
    for(let k of fields){
       choose('metric',k); choose('unit','mean');verify();
       choose('unit',part.seeds[part.seeds.length-1]);verify();
       let v=part.curves[b+'-'+t][k][0].at(-1)[5];
       check(matrix()[0].children[6].textContent===(v*100).toFixed(2)+'%');
    }
    for(let j=0;j<4;j++){
      document.querySelectorAll('#branchButtons button')[j].click();
      check(round===j);
      let data=part.log[t].find(x=>x.s===document.getElementById('seedPicker').value&&x.i===round);
      check(+document.querySelector('#stepHits span:last-child').innerText===data.trials[2][3]);
    }
    for(let [key,fn] of [['jumpOrder',crossed],['jumpRevision',changed]]){
      let el=document.getElementById(key);
      check(el.disabled===!part.log[t].some(fn));
      if(!el.disabled){el.click();check(fn(part.log[t].find(x=>x.s===document.getElementById('seedPicker').value&&x.i===round)))}
    }
    let on=matrix().length;
    document.querySelector('#legend button').click();check(on-1===matrix().length);
    document.querySelector('#legend button').click();check(on===matrix().length);
    for(let s of part.seeds){choose('seedPicker',s);check(document.getElementById('about').textContent.includes(s))}
  }
 }
 choose('batch',Object.keys(archive.data)[0]); choose('budget','K');choose('task','math');choose('unit','mean');verify();
 choose('seedPicker',batch().seeds[0]);document.querySelector('#branchButtons button').click();
 return JSON.stringify({checks,width:innerWidth,charts:matrix().length,batches:Object.keys(archive.data).length});
})()
"""#
@MainActor
final class LocalRun: NSObject,WKNavigationDelegate {
    var view:WKWebView!
    func run(){
        precondition(input.isFileURL && input.lastPathComponent=="explorer.html")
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
                    webView.evaluateJavaScript("document.getElementById('trialPanel').scrollIntoView()"){_,err in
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
