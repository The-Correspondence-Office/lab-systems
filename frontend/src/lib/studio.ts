export interface Character {
  id: number; revision: number; name: string; description: string; personality: string;
  images: {item:number; label:string}[]; mesh:number; loras:string[];
  mode:'custom'|'clone'|'design'; speaker:string; language:string; instruction:string; reference:number; reference_text:string;
}
export interface Line {
  character:number; prompt:string; instruction:string; target_ms:number; gap_ms:number; jobs:number[]; selected:number;
}
export interface Scene { id:number; revision:number; name:string; context:string; lines:Line[] }

type Call = <T>(method: string, path: string, body?: unknown) => Promise<T>;
export class StudioApi {
  constructor(private call: Call) {}
  characters = () => this.call<{characters:Character[]}>('GET','/api/characters').then(r => r.characters);
  scenes = () => this.call<{dialogue:Scene[]}>('GET','/api/dialogue').then(r => r.dialogue);
  saveCharacter = (c:Character) => this.save('characters', c);
  saveScene = (s:Scene) => this.save('dialogue', s);
  private save<T extends Scene|Character>(path:string, value:T) {
    return value.id ? this.call<T>('PUT', `/api/${path}/${value.id}`, value) : this.call<T>('POST', `/api/${path}`, value);
  }
  deleteCharacter = (c:Character) => this.call<void>('DELETE',`/api/characters/${c.id}?revision=${c.revision}`);
  deleteScene = (s:Scene) => this.call<void>('DELETE',`/api/dialogue/${s.id}?revision=${s.revision}`);
  takes = (s:Scene,index:number,count:number) => this.call<Scene>('POST',`/api/dialogue/${s.id}/takes`, {revision:s.revision,index,count});
  suggest = (s:Scene,index:number) => this.call<{instruction:string}>('POST',`/api/dialogue/${s.id}/suggest`, {revision:s.revision,index}).then(r=>r.instruction);
}
