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
 const reset=$('group').value;
 let expected=0;
 const checkNow=()=>{
   check(+($('step').value)===i && +$('now').innerText===i);
   check(+$('correct').textContent===p.steps[i]);
   check($('a0-result').textContent===int2(p.panels[0].logs[i][0]));
   check($('a1-result').textContent===int2(p.panels[1].logs[i][0]));
   check([...$('exams').children].filter(q=>q.getAttribute("aria-pressed")==="true").length===1);
   check(p.markers[refs][0]<=i && (refs===8 || p.markers[refs+1][0]>i));
   check($('metrics').children.length===4);
   check(!/NaN|undefined|Infinity|\[object Object\]|null/.test(document.body.innerText));
   check(document.querySelectorAll('.stroke svg').length===3);
   check(document.documentElement.scrollWidth<=window.innerWidth+2);
 };
 for(let h of groups){
   choose('group',h);
   for(let item of archive.filter(e=>e.h===h)){
      choose('person',item.seed);
      check(i===p.n && p.seed===item.seed);
      checkNow();
      expected+=p.n+1;
      $('prev').click();check(i===p.n-1);$('next').click();check(i===p.n);
      if(changes.length){
         $('back').click();check(i===Math.max(0,...changes.filter(k=>k<p.n))||i===p.n);
         jump(0);$('forward').click();check(i===changes[0]);
      }
      document.querySelectorAll('article details').forEach(x=>x.open=true);
      for(let k=0;k<9;k++){
         $('exams').children[k].click();
         check(i===p.markers[k][0]);checkNow();
      }
      $('play').click();check(i===0&&timer!==0);$('play').click();check(timer===0);
      for(let k of [0,1]){
        if(!$('a'+k+'-event').disabled){
          $('a'+k+'-event').click();check(i===p.panels[k].logs.findIndex(x=>x[0]!==9));
        }
      }
      checkNow();
   }
 }
 choose('group',reset);
 if(groups.includes("main")){
   choose("group","main");choose("person","1735072150");
   jump(588);check($('a0-result').textContent==="09");
   $('next').click();check($('a0-result').textContent==="10");
   $('next').click();check($('a0-result').textContent==="09");
   choose("group","replica");check(p.seed==="1777384567");
   check($('a0-result').textContent==="10" && $('a1-result').textContent==="09");
 }
 checkNow();
 if(\#(focusTrial ? "true" : "false")){
    document.querySelectorAll('article details').forEach(x=>x.open=true);
    jump(112);
 }
 return JSON.stringify({checks,people:archive.length,expected,viewport:window.innerWidth,width:document.documentElement.scrollWidth});
})()
"""#
@MainActor
final class LocalRun: NSObject,WKNavigationDelegate {
    var view:WKWebView!
    func run(){
        precondition(input.isFileURL && input.lastPathComponent=="stability.html")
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
                    webView.evaluateJavaScript("document.getElementById('p0').scrollIntoView()"){_,err in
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
