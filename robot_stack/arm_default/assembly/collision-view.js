import * as THREE from '/three.module.js';
import {assessCollision} from '/collision-math.js';
const names={base_link:'베이스',link1:'링크 1',link2:'링크 2',link3:'링크 3',link4:'링크 4',link5:'링크 5',link6:'링크 6',flange_link:'플랜지',gripper_base:'그리퍼 몸체',gripper_link1:'그리퍼 손가락 1',gripper_link2:'그리퍼 손가락 2',d435_body:'D435',d435_mount:'카메라 마운트',basket_floor:'바스켓 바닥',basket_front:'바스켓 앞벽',basket_back:'바스켓 뒷벽',basket_left:'바스켓 왼쪽 벽',basket_right:'바스켓 오른쪽 벽',scout_cad_envelope:'Scout 외곽 검사 상자',ground:'지면'};
const color={overlap:0xff525f,margin:0xffbd45};
export class CollisionView {
  constructor(scene,robot,links,model,render) {
    this.robot=robot;this.links=links;this.model=model;this.render=render;this.selected=null;this.pairs=[];this.enabled=true;
    this.status=document.getElementById('collisionStatus');this.list=document.getElementById('collisionPairs');
    this.layer=new THREE.Group();this.layer.position.copy(robot.position);scene.add(this.layer);
    this.materials=[];
    for(const link of Object.keys(model.spheres))for(const child of links[link].children)if(child.isMesh){
      this.materials.push({link,material:child.material,original:child.material.color.clone()});
    }
    this.sphere=new THREE.Mesh(new THREE.SphereGeometry(1,20,12),new THREE.MeshBasicMaterial({color:0xff525f,wireframe:true,transparent:true,opacity:.8,depthTest:false}));this.sphere.renderOrder=10;this.layer.add(this.sphere);
    this.obstacle=new THREE.Mesh(new THREE.BoxGeometry(1,1,1),new THREE.MeshBasicMaterial({color:0xff525f,wireframe:true,transparent:true,opacity:.7,depthTest:false}));this.obstacle.renderOrder=9;this.layer.add(this.obstacle);
    this.point=new THREE.Mesh(new THREE.SphereGeometry(.006,12,8),new THREE.MeshBasicMaterial({color:0xffffff,depthTest:false}));this.point.renderOrder=11;this.layer.add(this.point);
    this.connector=new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(),new THREE.Vector3()]),new THREE.LineBasicMaterial({color:0xffffff,depthTest:false}));this.connector.renderOrder=11;this.layer.add(this.connector);
    document.getElementById('collisionToggle').onchange=e=>{this.enabled=e.target.checked;this.paint();this.render();};
    this.clear('현재 피드백 대기');
  }
  update(gripperKnown) {
    const inverse=this.robot.matrixWorld.clone().invert(),matrices={};
    for(const name of Object.keys(this.model.spheres))matrices[name]=inverse.clone().multiply(this.links[name].matrixWorld).elements;
    this.pairs=assessCollision(this.model,matrices);
    if(!this.pairs.some(x=>x.key===this.selected))this.selected=this.pairs[0]?.key||null;
    const overlaps=this.pairs.filter(x=>x.severity==='overlap').length;
    this.status.textContent=`모델 겹침 ${overlaps}쌍 · 여유 부족 ${this.pairs.length-overlaps}쌍`+(gripperKnown?'':' · 그리퍼 개방폭 미확인: 80mm 가정');
    this.list.replaceChildren();
    for(const pair of this.pairs) {
      const button=document.createElement('button');button.type='button';button.className='collision-pair '+pair.severity;
      button.setAttribute('aria-pressed',String(pair.key===this.selected));
      button.textContent=`${names[pair.link]||pair.link} ↔ ${names[pair.obstacle]} · ${pair.distance<0?'겹침 '+(-pair.distance*1000).toFixed(1):'간격 '+(pair.distance*1000).toFixed(1)}mm / 여유 ${pair.margin*1000}mm`;
      button.onclick=()=>{this.selected=pair.key;this.paint();for(const b of this.list.children)b.setAttribute('aria-pressed',String(b===button));this.render();};this.list.append(button);
    }
    if(!this.pairs.length)this.list.textContent='이 장애물 모델에서 겹침·여유 부족 없음. 실제 안전 판정은 아닙니다.';
    document.getElementById('assemblyCanvas').dataset.collisionPairs=JSON.stringify(this.pairs.map(({link,obstacle,distance,margin})=>({link,obstacle,distance,margin})));
    this.paint();
  }
  paint() {
    const severity={};
    for(const p of this.pairs)if(severity[p.link]!=='overlap')severity[p.link]=p.severity;
    for(const item of this.materials){item.material.color.copy(item.original);if(this.enabled&&severity[item.link])item.material.color.setHex(color[severity[item.link]]);}
    const pair=this.pairs.find(x=>x.key===this.selected);this.layer.visible=this.enabled&&!!pair&&this.robot.visible;
    if(!pair)return;
    const box=this.model.boxes.find(x=>x.name===pair.obstacle),c=color[pair.severity];
    this.sphere.position.set(...pair.center);this.sphere.scale.setScalar(pair.radius);this.sphere.material.color.setHex(c);
    this.obstacle.position.set(...box.center);this.obstacle.scale.set(...box.dims);this.obstacle.material.color.setHex(c);
    this.point.position.set(...pair.nearest);
    const a=this.connector.geometry.attributes.position;a.setXYZ(0,...pair.center);a.setXYZ(1,...pair.nearest);a.needsUpdate=true;this.connector.geometry.computeBoundingSphere();
  }
  clear(message='피드백 지연 · 검사 중단') {
    this.pairs=[];this.selected=null;this.list.replaceChildren();this.status.textContent=message;this.layer.visible=false;
    for(const item of this.materials)item.material.color.copy(item.original);
    delete document.getElementById('assemblyCanvas').dataset.collisionPairs;
  }
}
