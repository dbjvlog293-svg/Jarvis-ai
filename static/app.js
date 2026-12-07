import * as THREE from "three";

const canvas=document.querySelector("#scene");
const scene=new THREE.Scene();
const camera=new THREE.PerspectiveCamera(35,1,.1,100);
camera.position.set(0,1.25,7.2);
const renderer=new THREE.WebGLRenderer({canvas,antialias:true,alpha:true});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));
renderer.setClearColor(0x000000,0);
scene.add(new THREE.AmbientLight(0x77cfff,1.5));
const key=new THREE.PointLight(0x39cfff,35,18);key.position.set(2,3,4);scene.add(key);
const rim=new THREE.PointLight(0x145bff,24,15);rim.position.set(-3,1,-2);scene.add(rim);
const avatar=new THREE.Group();scene.add(avatar);
const holoMat=new THREE.MeshStandardMaterial({color:0x36cfff,emissive:0x087bbd,emissiveIntensity:1.5,metalness:.25,roughness:.28,transparent:true,opacity:.78});
const glowMat=new THREE.MeshBasicMaterial({color:0x48dfff,transparent:true,opacity:.2,wireframe:true});
function part(geo,mat,x,y,z,sx=1,sy=1,sz=1){const m=new THREE.Mesh(geo,mat);m.position.set(x,y,z);m.scale.set(sx,sy,sz);avatar.add(m);return m}
const sphere=new THREE.SphereGeometry(1,32,24);
const torso=part(new THREE.CapsuleGeometry(.43,.95,8,16),holoMat,0,1.65,0,.82,1,0.52);
part(sphere,holoMat,0,2.78,0,.43,.53,.42); // head
part(new THREE.TorusGeometry(.43,.025,8,48),glowMat,0,2.78,.01,1,1,.95);
part(new THREE.CylinderGeometry(.19,.22,.15,24),holoMat,0,2.32,0,1,1,1);
const armGeo=new THREE.CapsuleGeometry(.12,.75,6,12);
const leftArm=part(armGeo,holoMat,-.58,1.85,0,1,1,1);leftArm.rotation.z=-.22;
const rightArm=part(armGeo,holoMat,.58,1.85,0,1,1,1);rightArm.rotation.z=.22;
const legGeo=new THREE.CapsuleGeometry(.16,.85,6,12);
const leftLeg=part(legGeo,holoMat,-.23,.55,0,1,1,1);
const rightLeg=part(legGeo,holoMat,.23,.55,0,1,1,1);
const wire=new THREE.Group();avatar.add(wire);
const wireTorso=new THREE.Mesh(new THREE.CapsuleGeometry(.44,.98,8,12),glowMat);wireTorso.position.set(0,1.65,0);wire.add(wireTorso);
const wireHead=new THREE.Mesh(new THREE.SphereGeometry(.44,18,14),glowMat);wireHead.position.y=2.78;wire.add(wireHead);
const halo=new THREE.Mesh(new THREE.TorusGeometry(1.15,.012,8,96),new THREE.MeshBasicMaterial({color:0x20bfff,transparent:true,opacity:.7}));halo.rotation.x=Math.PI/2;halo.position.y=.04;avatar.add(halo);
const floorRing=new THREE.Mesh(new THREE.TorusGeometry(1.55,.012,8,96),new THREE.MeshBasicMaterial({color:0x2abfff,transparent:true,opacity:.45}));floorRing.rotation.x=Math.PI/2;floorRing.position.y=-.05;avatar.add(floorRing);
function resize(){const w=canvas.clientWidth,h=canvas.clientHeight;renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix()}new ResizeObserver(resize).observe(canvas);resize();
let auto=true,drag=false,px=0,py=0,targetRot=0,targetTilt=0;
canvas.addEventListener("pointerdown",e=>{drag=true;px=e.clientX;py=e.clientY;canvas.setPointerCapture(e.pointerId)});
canvas.addEventListener("pointermove",e=>{if(!drag)return;targetRot+=(e.clientX-px)*.009;targetTilt=Math.max(-.45,Math.min(.45,targetTilt+(e.clientY-py)*.004));px=e.clientX;py=e.clientY});
canvas.addEventListener("pointerup",()=>drag=false);canvas.addEventListener("pointercancel",()=>drag=false);
canvas.addEventListener("wheel",e=>{camera.position.z=Math.max(4,Math.min(9,camera.position.z+e.deltaY*.006))},{passive:true});
let t=0;function animate(){requestAnimationFrame(animate);t+=.016;if(auto&&!drag)targetRot+=.002;avatar.rotation.y+=(targetRot-avatar.rotation.y)*.12;avatar.rotation.x+=(targetTilt-avatar.rotation.x)*.12;torso.position.y=1.65+Math.sin(t*1.5)*.025;halo.rotation.z+=.003;renderer.render(scene,camera)}animate();
document.querySelector("#rotateBtn").onclick=()=>{auto=!auto;document.querySelector("#rotateBtn").textContent="AUTO ROTATE: "+(auto?"ON":"OFF")};
document.querySelector("#modeBtn").onclick=()=>{document.body.classList.toggle("pro-mode");document.querySelector("#modeBtn").textContent=document.body.classList.contains("pro-mode")?"PROFESSIONAL MODE ACTIVE":"SHIFT TO PROFESSIONAL MODE";document.querySelector(".stage").animate([{filter:"brightness(1)"},{filter:"brightness(2.2) hue-rotate(20deg)"},{filter:"brightness(1.1)"}],{duration:900})};

const log=document.querySelector("#chatLog"),input=document.querySelector("#prompt"),state=document.querySelector("#state");
function add(text,who){const d=document.createElement("div");d.className="bubble "+who;d.textContent=text;log.appendChild(d);log.scrollTop=log.scrollHeight}
async function send(){const message=input.value.trim();if(!message)return;input.value="";add(message,"user");state.textContent="THINKING";try{const r=await fetch("/api/chat",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({message})});const data=await r.json();if(!r.ok)throw new Error(data.detail||"Server error");add(data.reply,"jarvis");speak(data.reply);state.textContent="READY"}catch(e){add("Connection error: "+e.message,"jarvis");state.textContent="ERROR"}}
document.querySelector("#send").onclick=send;input.addEventListener("keydown",e=>{if(e.key==="Enter")send()});
function speak(text){if(!("speechSynthesis"in window))return;const u=new SpeechSynthesisUtterance(text);u.lang=/[\u0D00-\u0D7F]/.test(text)?"ml-IN":"en-IN";speechSynthesis.cancel();speechSynthesis.speak(u)}
const SR=window.SpeechRecognition||window.webkitSpeechRecognition;
document.querySelector("#mic").onclick=()=>{if(!SR){document.querySelector("#voiceNote").textContent="This browser does not support Speech Recognition. Try Chrome.";return}const rec=new SR();rec.lang=navigator.language||"en-IN";rec.interimResults=false;rec.onresult=e=>{input.value=e.results[0][0].transcript;send()};rec.onerror=e=>document.querySelector("#voiceNote").textContent="Microphone: "+e.error;rec.start()};
document.querySelector("#cameraBtn").onclick=async()=>{try{const stream=await navigator.mediaDevices.getUserMedia({video:true});stream.getTracks().forEach(t=>t.stop());document.querySelector("#voiceNote").textContent="Camera permission granted. Full hand tracking integration is not enabled in this build yet."}catch(e){document.querySelector("#voiceNote").textContent="Camera permission unavailable: "+e.message}};
