extends SkeletonModifier3D

var skin
var mounted = false
var aim = 0.
var loose = 0.
var slash = 0.
var pose
var inverse
var bones
var reins=[]
var weapon
var blade
var mantle
var quiver

func _ready():
	bones=get_skeleton()
	skin=bones.get_parent().get_parent().get_parent()
	weapon=bones.find_child("Ranger_Bow2",true,false)
	if weapon: weapon.visible=false

func joint(i):
	return pose*bones.get_bone_global_pose(i)

func put(i,tr):
	bones.set_bone_global_pose(i,inverse*tr)

func bend(i,tr,dest,tip):
	tr.basis=Basis(Quaternion((tip-tr.origin).normalized(),(dest-tr.origin).normalized()))*tr.basis
	put(i,tr)

func _process_modification_with_delta(_d: float):
	if not bones or not blade: return
	pose=skin.global_transform.affine_inverse()*bones.global_transform
	inverse=pose.affine_inverse()
	var origin=joint(3).origin
	if mounted:
		for i in 2:
			var sign_x=i*2-1
			var first=25+i*2
			var thigh=joint(first)
			var knee=joint(first+1)
			var foot=joint(1 if i==0 else 30)
			var start=knee.origin
			var dest=thigh.origin+Vector3(sign_x*.264,-.15,-.166)
			bend(first,thigh,dest,knee.origin)
			knee.origin=dest
			var sole=dest+Vector3(sign_x*.033,-.346,.023)
			bend(first+1,knee,sole,foot.origin+dest-start)
			foot.origin=sole
			put(1 if i==0 else 30,foot)
		var chest=joint(4)
		chest.basis=Basis(Vector3.UP,aim)*chest.basis
		put(4,chest)
		for i in 2:
			var first=9+i*8
			var s=i*2-1
			var arm=joint(first)
			var elbow=joint(first+1)
			var hand=joint(first+2)
			var from=elbow.origin
			var to=Vector3(s*.247,.634,.038)
			var grip=Vector3(s*.17,.63,-.232)
			if loose>.39:
				to=Vector3(s*.247,.803,.015 if i else .259)
				grip=Vector3(s*.081,.855,-.194 if i else .061)
			elif slash>0 and i:
				to=Vector3(.377,.797,.015)
				grip=Vector3(.408,.784,-.19)
			to=origin+(to-origin).rotated(Vector3.UP,aim)
			grip=origin+(grip-origin).rotated(Vector3.UP,aim)
			bend(first,arm,to,from)
			elbow.origin=to
			bend(first+1,elbow,grip,hand.origin+to-from)
			hand.origin=grip
			put(first+2,hand)
			var rein=reins[i]
			var end=Vector3(.122*s,.463,-.992)
			rein.transform=Transform3D(Basis.looking_at(end-grip)*Basis.from_scale(Vector3(.022,.022,end.distance_to(grip))),end.lerp(grip,.5))
	mantle.position=joint(6).origin+Vector3(-.08,.05,.176).rotated(Vector3.UP,aim)
	quiver.position=joint(4).origin+Vector3(-.166,.018,.12).rotated(Vector3.UP,aim)
	blade.position=joint(19).origin+Vector3(0,-.1,0)
	blade.rotation=Vector3(clampf(slash*7-3,-2.35,.38) if slash>0 else -.86,aim,-.51)

